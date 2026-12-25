from __future__ import annotations

import json
import pathlib
from unittest import mock

import numpy as np
import pytest

from stepcovnet import beat_tracking, e2e_eval, runtime
from stepcovnet.core import pretrained, wsl_gpu
from stepcovnet.e2e_eval import (
    cli as e2e_cli_mod,
)
from stepcovnet.e2e_eval import stage1_cache, stage_helpers, types
from stepcovnet.e2e_eval.sweeps import s1_cpu_sweep_cli, s1_cpu_sweep_io
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import phrase_consistency


def _build_fixture(
    tmp_path: pathlib.Path,
) -> tuple[
    s1_cpu_sweep_io.CachedSongRawS1, types.E2eSongGroup, types.E2eChartGroundTruth
]:
    n_beats = 24
    beat_times = np.arange(n_beats, dtype=np.float64) * 0.5
    downbeat_times = np.arange(0, n_beats, 4, dtype=np.float64) * 0.5
    grid = beat_tracking.BeatGrid(
        beat_times=beat_times,
        downbeat_times=downbeat_times,
        bpm=120.0,
        tracker=beat_tracking.TRACKER_LIBROSA,
    )
    rng = np.random.default_rng(23)
    feats = rng.normal(size=(n_beats, 2, 4)).astype(np.float32)
    feats[4:8] = feats[0:4]
    lag_sims, valid_row = phrase_consistency.precompute_beat_lag_similarities(
        feats, max_lag=16
    )
    probs = np.full((n_beats, 48), 0.1, dtype=np.float32)
    probs[0:4, 0] = 0.92
    probs[4:8, 0] = 0.42
    probs[8:12, 0] = 0.85
    gt_times = beat_times[0:12].copy()
    audio_file = tmp_path / "song_a.ogg"
    audio_file.write_bytes(b"ogg-bytes")
    rms_times = np.linspace(0.0, 12.0, 121, dtype=np.float64)
    rms_vals = np.full((121,), 0.40, dtype=np.float64)
    sample = s1_cpu_sweep_io.CachedSongRawS1(
        song_key="pack/song_a",
        audio_path=str(audio_file),
        adj_grid=grid,
        min_time_sec=None,
        lag_sims=lag_sims,
        valid_row=valid_row,
        rms_env=(rms_vals, rms_times, 0.40),
        charts=(
            s1_cpu_sweep_io.CachedChartRawS1(
                difficulty="challenge",
                meter=10,
                target_density=1.0,
                probs=probs,
                offsets=np.zeros((n_beats, 48), dtype=np.float32),
                eff_allowed_slots=tuple(sorted(stage1_inference.SLOTS_16TH_24TH)),
                target_n_steps=12,
                gt_times_sec=gt_times,
            ),
        ),
    )
    chart_gt = types.E2eChartGroundTruth(
        song_key=sample.song_key,
        normalized_id="song_a",
        difficulty="challenge",
        meter=10,
        gt_times_sec=gt_times,
        gt_arrow_codes=np.ones(gt_times.shape, dtype=np.int64),
        n_gt_beats=n_beats,
        target_density=1.0,
        gt_beats=np.arange(gt_times.size, dtype=np.float64),
    )
    group = types.E2eSongGroup(
        song_key=sample.song_key,
        normalized_id="song_a",
        audio_path=str(audio_file),
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=(chart_gt,),
    )
    return sample, group, chart_gt


def test_raw_song_cache_path_isolation_and_cli_arg_validation(
    tmp_path: pathlib.Path,
) -> None:
    _, group, chart_gt = _build_fixture(tmp_path)
    cache_dir = tmp_path / "cache"
    gd = s1_cpu_sweep_io.beat_grid_digest(group.oracle_grid.beat_times)
    p_base = s1_cpu_sweep_cli.raw_song_cache_path(
        cache_dir, "fp1", group, mode="oracle_grid", beat_grid_digest=gd
    )
    # Different difficulty subset.
    hard_group = types.E2eSongGroup(
        song_key=group.song_key,
        normalized_id=group.normalized_id,
        audio_path=group.audio_path,
        oracle_grid=group.oracle_grid,
        gt_bpm=120.0,
        charts=(
            types.E2eChartGroundTruth(
                song_key=chart_gt.song_key,
                normalized_id=chart_gt.normalized_id,
                difficulty="hard",
                meter=8,
                gt_times_sec=chart_gt.gt_times_sec,
                gt_arrow_codes=chart_gt.gt_arrow_codes,
                n_gt_beats=chart_gt.n_gt_beats,
                target_density=chart_gt.target_density,
                gt_beats=chart_gt.gt_beats,
            ),
        ),
    )
    # Same difficulty/meter, different target_density.
    dens_group = types.E2eSongGroup(
        song_key=group.song_key,
        normalized_id=group.normalized_id,
        audio_path=group.audio_path,
        oracle_grid=group.oracle_grid,
        gt_bpm=120.0,
        charts=(
            types.E2eChartGroundTruth(
                song_key=chart_gt.song_key,
                normalized_id=chart_gt.normalized_id,
                difficulty="challenge",
                meter=10,
                gt_times_sec=chart_gt.gt_times_sec,
                gt_arrow_codes=chart_gt.gt_arrow_codes,
                n_gt_beats=chart_gt.n_gt_beats,
                target_density=1.25,
                gt_beats=chart_gt.gt_beats,
            ),
        ),
    )
    # Missing audio path token.
    missing_audio_group = types.E2eSongGroup(
        song_key=group.song_key,
        normalized_id=group.normalized_id,
        audio_path=str(tmp_path / "does_not_exist.ogg"),
        oracle_grid=group.oracle_grid,
        gt_bpm=120.0,
        charts=group.charts,
    )
    p_hard = s1_cpu_sweep_cli.raw_song_cache_path(
        cache_dir, "fp1", hard_group, mode="oracle_grid", beat_grid_digest=gd
    )
    p_dens = s1_cpu_sweep_cli.raw_song_cache_path(
        cache_dir, "fp1", dens_group, mode="oracle_grid", beat_grid_digest=gd
    )
    p_missing = s1_cpu_sweep_cli.raw_song_cache_path(
        cache_dir, "fp1", missing_audio_group, mode="oracle_grid", beat_grid_digest=gd
    )
    p_new_grid = s1_cpu_sweep_cli.raw_song_cache_path(
        cache_dir, "fp1", group, mode="oracle_grid", beat_grid_digest="other_grid"
    )
    assert len({p_base, p_hard, p_dens, p_missing, p_new_grid}) == 5

    parser = s1_cpu_sweep_cli.build_parser()
    with pytest.raises(ValueError, match="not both"):
        s1_cpu_sweep_cli.validate_sweep_cli_args(
            parser.parse_args(
                [
                    "--training_index_paths",
                    "a.json",
                    "--onset_model_path",
                    "m1.pt",
                    "--onset_model_paths",
                    "m2.pt",
                ]
            )
        )
    with pytest.raises(ValueError, match="requires --onset_model_paths"):
        s1_cpu_sweep_cli.validate_sweep_cli_args(
            parser.parse_args(
                ["--training_index_paths", "a.json", "--onset_weights", "1.0"]
            )
        )
    with pytest.raises(ValueError, match="length must match"):
        s1_cpu_sweep_cli.validate_sweep_cli_args(
            parser.parse_args(
                [
                    "--training_index_paths",
                    "a.json",
                    "--onset_model_paths",
                    "m1.pt",
                    "m2.pt",
                    "--onset_weights",
                    "1.0",
                ]
            )
        )


def test_extract_or_load_handles_bad_zip_live_gt_refresh_and_e2e_grid_invalidation(
    tmp_path: pathlib.Path,
) -> None:
    sample, group, chart_gt = _build_fixture(tmp_path)
    cache_dir = tmp_path / "cache"
    raw_fp = "fp_extract_test"
    oracle_gd = s1_cpu_sweep_io.beat_grid_digest(group.oracle_grid.beat_times)
    chal_path = s1_cpu_sweep_cli.raw_song_cache_path(
        cache_dir,
        raw_fp,
        group,
        mode=types.MODE_ORACLE_GRID,
        beat_grid_digest=oracle_gd,
    )
    # Seed a truncated ZIP header (triggers zipfile.BadZipFile, not ValueError).
    chal_path.parent.mkdir(parents=True, exist_ok=True)
    chal_path.write_bytes(b"PK\x03\x04truncated")

    load_calls = 0

    def _load_model() -> object:
        nonlocal load_calls
        load_calls += 1
        return object()

    def _fake_predict(
        *_a: object, **kw: object
    ) -> tuple[dict[str, np.ndarray], beat_tracking.BeatGrid]:
        ctx = kw["out_raw_decode_context"]
        assert isinstance(ctx, dict)
        presets = kw["difficulties"]
        assert isinstance(presets, list)
        p_name = presets[0].name
        ctx.update(
            {
                "adj_grid": sample.adj_grid,
                "min_time_sec": None,
                "adj_beat_mert": np.ones((24, 2, 4), dtype=np.float32),
                "rms_env": sample.rms_env,
                "raw_probs_by_key": {p_name: sample.charts[0].probs},
                "offsets_by_key": {p_name: sample.charts[0].offsets},
                "eff_allowed_slots_by_key": {
                    p_name: sample.charts[0].eff_allowed_slots
                },
                "target_n_steps_by_key": {p_name: sample.charts[0].target_n_steps},
            }
        )
        return {p_name: np.zeros((0,), dtype=np.float64)}, sample.adj_grid

    dec = types.E2eDecodingConfig(
        s1_bar_phase_tta=True,
        s1_intro_preroll_beats=16,
        s1_beat_vocab_blend_weight=0.1,
        s1_beat_hmm_alpha=0.2,
        s1_beat_card_weight=0.3,
    )
    with (
        mock.patch.object(
            stage1_inference,
            "resolve_stage1_beat_hmm_params",
            return_value=(np.zeros(1), np.zeros(1), np.zeros(1)),
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "predict_itgpt_pack_from_audio",
            side_effect=_fake_predict,
            autospec=True,
        ),
    ):
        songs1, stats1 = s1_cpu_sweep_cli.extract_or_load_raw_s1_songs(
            [group],
            cache_dir=cache_dir,
            raw_fingerprint=raw_fp,
            mode=types.MODE_ORACLE_GRID,
            decoding_cfg=dec,
            load_onset_model_fn=_load_model,
            device="cpu",
            onset_paths=["m.pt"],
        )
    assert load_calls == 1 and stats1 == {"cache_hits": 0, "cache_misses": 1}
    assert len(songs1) == 1

    # Warm hit with updated live gt_times_sec refreshes GT and skips model + device!
    updated_gt = chart_gt.gt_times_sec + 0.01
    updated_group = types.E2eSongGroup(
        song_key=group.song_key,
        normalized_id=group.normalized_id,
        audio_path=group.audio_path,
        oracle_grid=group.oracle_grid,
        gt_bpm=120.0,
        charts=(
            types.E2eChartGroundTruth(
                song_key=chart_gt.song_key,
                normalized_id=chart_gt.normalized_id,
                difficulty=chart_gt.difficulty,
                meter=chart_gt.meter,
                gt_times_sec=updated_gt,
                gt_arrow_codes=chart_gt.gt_arrow_codes,
                n_gt_beats=chart_gt.n_gt_beats,
                target_density=chart_gt.target_density,
                gt_beats=chart_gt.gt_beats,
            ),
        ),
    )
    dev_calls = 0

    def _fail_dev() -> str:
        nonlocal dev_calls
        dev_calls += 1
        return "cpu"

    songs2, stats2 = s1_cpu_sweep_cli.extract_or_load_raw_s1_songs(
        [updated_group],
        cache_dir=cache_dir,
        raw_fingerprint=raw_fp,
        mode=types.MODE_ORACLE_GRID,
        decoding_cfg=dec,
        load_onset_model_fn=_load_model,
        device=_fail_dev,
    )
    assert load_calls == 1 and dev_calls == 0
    assert stats2 == {"cache_hits": 1, "cache_misses": 0}
    assert np.allclose(songs2[0].charts[0].gt_times_sec, updated_gt, atol=0.0)

    # Tampered cached file with mismatched chart metadata forces re-extraction
    # (and covers hmm_params=None branch).
    mismatched_bundle = s1_cpu_sweep_io.CachedSongRawS1(
        song_key=sample.song_key,
        audio_path=sample.audio_path,
        adj_grid=sample.adj_grid,
        min_time_sec=None,
        lag_sims=sample.lag_sims,
        valid_row=sample.valid_row,
        rms_env=sample.rms_env,
        charts=(sample.charts[0], sample.charts[0]),
    )
    s1_cpu_sweep_io.save_raw_s1_song_npz(chal_path, mismatched_bundle)
    with (
        mock.patch.object(
            stage1_inference,
            "resolve_stage1_beat_hmm_params",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "predict_itgpt_pack_from_audio",
            side_effect=_fake_predict,
            autospec=True,
        ),
    ):
        _, stats3 = s1_cpu_sweep_cli.extract_or_load_raw_s1_songs(
            [group],
            cache_dir=cache_dir,
            raw_fingerprint=raw_fp,
            mode=types.MODE_ORACLE_GRID,
            decoding_cfg=dec,
            load_onset_model_fn=_load_model,
            device=lambda: "cpu",
        )
    assert stats3 == {"cache_hits": 0, "cache_misses": 1}

    # Mode=e2e cold -> warm hit -> grid regenerated invalidates cache!
    grid_cache = stage1_cache.E2eStage1Cache(cache_dir)
    e2e_grid_v1 = sample.adj_grid
    e2e_grid_v2 = beat_tracking.BeatGrid(
        beat_times=sample.adj_grid.beat_times + 0.05,
        downbeat_times=sample.adj_grid.downbeat_times + 0.05,
        bpm=120.0,
        tracker=beat_tracking.TRACKER_LIBROSA,
    )
    active_grid_box = [e2e_grid_v1]

    def _fake_resolve_grid(
        song: types.E2eSongGroup,
        *,
        mode: str,
        decoding: types.E2eDecodingConfig,
        cache: stage1_cache.E2eStage1Cache,
        device: object,
    ) -> beat_tracking.BeatGrid:
        g = active_grid_box[0]
        cache.save_grid(
            g,
            song_key=song.song_key,
            beat_mode=mode,
            beat_tracker=decoding.beat_tracker,
            snap_beats=decoding.snap_beats,
        )
        return g

    with (
        mock.patch.object(
            stage_helpers,
            "resolve_grid_for_mode",
            side_effect=_fake_resolve_grid,
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "predict_itgpt_pack_from_audio",
            side_effect=_fake_predict,
            autospec=True,
        ),
    ):
        _, st_e2e_cold = s1_cpu_sweep_cli.extract_or_load_raw_s1_songs(
            [group],
            cache_dir=cache_dir,
            raw_fingerprint=raw_fp,
            mode=types.MODE_E2E,
            decoding_cfg=types.E2eDecodingConfig(),
            load_onset_model_fn=_load_model,
            device="cpu",
        )
        _, st_e2e_warm = s1_cpu_sweep_cli.extract_or_load_raw_s1_songs(
            [group],
            cache_dir=cache_dir,
            raw_fingerprint=raw_fp,
            mode=types.MODE_E2E,
            decoding_cfg=types.E2eDecodingConfig(),
            load_onset_model_fn=_load_model,
            device=_fail_dev,
        )
        # Overwrite cached beat grid to simulate regenerated beat tracker output.
        grid_cache.save_grid(
            e2e_grid_v2,
            song_key=group.song_key,
            beat_mode=types.MODE_E2E,
            beat_tracker=types.E2eDecodingConfig().beat_tracker,
            snap_beats=types.E2eDecodingConfig().snap_beats,
        )
        active_grid_box[0] = e2e_grid_v2
        _, st_e2e_regen = s1_cpu_sweep_cli.extract_or_load_raw_s1_songs(
            [group],
            cache_dir=cache_dir,
            raw_fingerprint=raw_fp,
            mode=types.MODE_E2E,
            decoding_cfg=types.E2eDecodingConfig(),
            load_onset_model_fn=_load_model,
            device="cpu",
        )
    assert st_e2e_cold == {"cache_hits": 0, "cache_misses": 1}
    assert st_e2e_warm == {"cache_hits": 1, "cache_misses": 0}
    assert st_e2e_regen == {"cache_hits": 0, "cache_misses": 1}


def test_cli_main_end_to_end_warm_auto_fallback_and_errors(
    tmp_path: pathlib.Path,
) -> None:
    sample, group, _ = _build_fixture(tmp_path)
    cache_dir = tmp_path / "cache"
    out_json = tmp_path / "sweep_out.json"

    def _fake_predict(
        *_a: object, **kw: object
    ) -> tuple[dict[str, np.ndarray], beat_tracking.BeatGrid]:
        ctx = kw["out_raw_decode_context"]
        assert isinstance(ctx, dict)
        presets = kw["difficulties"]
        assert isinstance(presets, list)
        p_name = presets[0].name
        ctx.update(
            {
                "adj_grid": sample.adj_grid,
                "min_time_sec": None,
                "adj_beat_mert": np.ones((24, 2, 4), dtype=np.float32),
                "rms_env": sample.rms_env,
                "raw_probs_by_key": {p_name: sample.charts[0].probs},
                "offsets_by_key": {p_name: sample.charts[0].offsets},
                "eff_allowed_slots_by_key": {
                    p_name: sample.charts[0].eff_allowed_slots
                },
                "target_n_steps_by_key": {p_name: sample.charts[0].target_n_steps},
            }
        )
        return {p_name: np.zeros((0,), dtype=np.float64)}, sample.adj_grid

    with (
        mock.patch.object(wsl_gpu, "bootstrap_gpu_script", autospec=True),
        mock.patch.object(wsl_gpu, "guard_pytorch_gpu_job", autospec=True),
        mock.patch.object(
            pretrained, "resolve_onset_model_path", return_value="m1.pt", autospec=True
        ),
        mock.patch.object(
            e2e_eval, "load_e2e_song_groups", return_value=[group], autospec=True
        ),
        mock.patch.object(
            stage1_inference,
            "load_onset_model_auto",
            return_value=object(),
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "load_onset_models_auto",
            return_value=object(),
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "predict_itgpt_pack_from_audio",
            side_effect=_fake_predict,
            autospec=True,
        ),
    ):
        rc = s1_cpu_sweep_cli.main(
            [
                "--training_index_paths",
                "dummy.json",
                "--cache_dir",
                str(cache_dir),
                "--mode",
                "oracle_grid",
                "--max_lag",
                "8",
                "--phrase_lags",
                "4,16",
                "--phrase_alphas",
                "0.15",
                "0.25",
                "--quiet_rel_dbs",
                "-18.0",
                "--inspect_rare_quantiles",
                "--output",
                str(out_json),
            ]
        )
        assert rc == 0 and out_json.is_file()
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        assert payload["cache_stats"] == {"cache_hits": 0, "cache_misses": 1}
        assert "32nd" in payload["rare_slot_quantiles"]
        assert any(a["arm"]["name"] == "quiet_-18db" for a in payload["arms"])

        # Warm hit on identical args skips runtime.resolve_device and model load.
        with mock.patch.object(
            runtime,
            "resolve_device",
            side_effect=AssertionError("should not resolve device on warm hit"),
            autospec=True,
        ):
            rc_warm = s1_cpu_sweep_cli.main(
                [
                    "--training_index_paths",
                    "dummy.json",
                    "--cache_dir",
                    str(cache_dir),
                    "--mode",
                    "oracle_grid",
                    "--max_lag",
                    "8",
                    "--phrase_lags",
                    "4,16",
                    "--phrase_alphas",
                    "0.15",
                ]
            )
            assert rc_warm == 0

        # Auto cache_dir falls back to cwd repo_root when default repo_root returns None.
        with mock.patch.object(
            e2e_cli_mod,
            "resolve_cli_cache_dir",
            side_effect=[None, str(cache_dir)],
            autospec=True,
        ):
            rc_auto = s1_cpu_sweep_cli.main(
                [
                    "--training_index_paths",
                    "dummy.json",
                    "--cache_dir",
                    "auto",
                    "--mode",
                    "oracle_grid",
                ]
            )
            assert rc_auto == 0

        # Ensemble CLI path.
        rc_ens = s1_cpu_sweep_cli.main(
            [
                "--training_index_paths",
                "dummy.json",
                "--onset_model_paths",
                "m1.pt",
                "m2.pt",
                "--onset_weights",
                "0.5",
                "0.5",
                "--cache_dir",
                str(cache_dir),
                "--mode",
                "oracle_grid",
                "--phrase_alphas",
                "0.15",
            ]
        )
        assert rc_ens == 0

        # Disabled cache_dir raises cleanly.
        with pytest.raises(ValueError, match="--cache_dir"):
            s1_cpu_sweep_cli.main(
                ["--training_index_paths", "dummy.json", "--cache_dir", "none"]
            )

        # Invalid decode knob fails fast before loading songs/models.
        with pytest.raises(ValueError, match="quiet_rel_db"):
            s1_cpu_sweep_cli.main(
                [
                    "--training_index_paths",
                    "dummy.json",
                    "--quiet_rel_dbs",
                    "5.0",
                ]
            )

    with (
        mock.patch.object(wsl_gpu, "bootstrap_gpu_script", autospec=True),
        mock.patch.object(
            pretrained, "resolve_onset_model_path", return_value="m1.pt", autospec=True
        ),
        mock.patch.object(
            e2e_eval, "load_e2e_song_groups", return_value=[], autospec=True
        ),
        pytest.raises(ValueError, match="No valid songs"),
    ):
        s1_cpu_sweep_cli.main(["--training_index_paths", "dummy.json"])
