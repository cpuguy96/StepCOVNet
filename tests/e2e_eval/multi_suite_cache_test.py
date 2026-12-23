from __future__ import annotations

import json
import pathlib
from typing import Any
from unittest import mock

import numpy as np
import torch

from stepcovnet import beat_tracking, e2e_eval, generator, runtime
from stepcovnet.core import pretrained, wsl_gpu
from stepcovnet.e2e_eval import (
    cli as eval_cli_mod,
)
from stepcovnet.e2e_eval import (
    multi_suite,
    stage1_cache,
    stage_helpers,
    types,
    watchdog,
)
from stepcovnet.stage1 import inference as stage1_inference


def _fake_report(
    run_name: str,
    *,
    e2e_score: float = 0.80,
    modes: tuple[str, ...] = ("e2e",),
) -> dict[str, Any]:
    return {
        "schema_version": types.SCHEMA_VERSION,
        "run_name": run_name,
        "n_songs": 4,
        "n_charts": 12,
        "modes": {
            mode: {
                "e2e_score": e2e_score,
                "ev_f1_20ms": 0.78,
                "ev_f1_50ms": 0.83,
                "matched_note_kind_acc": 0.90,
                "matched_k4_arrow_acc": 0.75,
                "arrow_dist_match": 0.92,
                "style_match": 0.88,
                "density_ratio": 1.0,
                "n_violations": 0,
                "sm_tick_collisions": 0,
                "pack_monotonicity_rate": 1.0,
                "sec_per_song": 1.2,
                "guardrails_pass": True,
                "guardrail_failures": [],
            }
            for mode in modes
        },
        "attribution": {
            "attribution_scope": "e2e_only",
            "primary_bottleneck": "none",
            "recommended_action": "keep",
        },
    }


def _make_song(tmp_path: pathlib.Path, key: str = "bundle/song1") -> types.E2eSongGroup:
    beat_times = np.arange(8, dtype=np.float64) * 0.5
    grid = beat_tracking.BeatGrid(
        beat_times=beat_times,
        downbeat_times=beat_times[::4],
        bpm=120.0,
        tracker="oracle",
    )
    chart = types.E2eChartGroundTruth(
        song_key=key,
        normalized_id="song1",
        difficulty="challenge",
        meter=10,
        gt_times_sec=np.array([0.5, 1.0, 1.5], dtype=np.float64),
        gt_arrow_codes=np.array([1, 2, 4], dtype=np.int64),
        n_gt_beats=8,
        target_density=1.5,
        gt_beats=np.array([1.0, 2.0, 3.0], dtype=np.float64),
    )
    return types.E2eSongGroup(
        song_key=key,
        normalized_id="song1",
        audio_path=str(tmp_path / "song1.ogg"),
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=(chart,),
    )


def test_phase1_is_fully_cached_and_runner_skips_stage2_offload(
    tmp_path: pathlib.Path,
) -> None:
    song = _make_song(tmp_path)
    grid = song.oracle_grid
    chart = song.charts[0]
    decoding = types.E2eDecodingConfig(
        selection_s1_hold_prior_alpha=0.5,
        s1_hold_end_alpha=0.25,
        selection_s1_jump_prior_alpha=0.3,
    )

    class _AuxModel:
        pass

    model = _AuxModel()
    disabled_cache = stage1_cache.E2eStage1Cache(None, onset_fingerprint="fp")
    assert not stage_helpers.phase1_is_fully_cached(
        [song],
        modes=(types.MODE_E2E,),
        decoding=decoding,
        onset_model=model,
        cache=disabled_cache,
    )

    cache = stage1_cache.E2eStage1Cache(tmp_path / "s1c", onset_fingerprint="fp")
    assert not stage_helpers.phase1_is_fully_cached(
        [song],
        modes=(types.MODE_E2E,),
        decoding=decoding,
        onset_model=model,
        cache=cache,
        check_silence_fp=True,
    )

    with (
        mock.patch.object(
            stage1_inference,
            "onset_model_supports_hold_probs",
            return_value=True,
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "onset_model_supports_hold_end_probs",
            return_value=True,
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "onset_model_supports_jump_probs",
            return_value=True,
            autospec=True,
        ),
    ):
        assert not stage_helpers.phase1_is_fully_cached(
            [song],
            modes=(types.MODE_E2E,),
            decoding=decoding,
            onset_model=model,
            cache=cache,
        )
        cache.save_grid(
            grid,
            song_key=song.song_key,
            beat_mode=types.MODE_E2E,
            beat_tracker=decoding.beat_tracker,
            snap_beats=decoding.snap_beats,
        )
        assert not stage_helpers.phase1_is_fully_cached(
            [song],
            modes=(types.MODE_E2E,),
            decoding=decoding,
            onset_model=model,
            cache=cache,
            want_stems48_44k=True,
        )
        cache.save_stems48_44k(
            np.zeros((8, 48, 36), dtype=np.float16),
            song_key=song.song_key,
            beat_mode=types.MODE_E2E,
            beat_times=grid.beat_times,
        )
        assert not stage_helpers.phase1_is_fully_cached(
            [song],
            modes=(types.MODE_E2E,),
            decoding=decoding,
            onset_model=model,
            cache=cache,
            want_stems48_44k=True,
        )
        onsets = np.array([0.5, 1.0, 1.5], dtype=np.float64)
        cache.save_onsets(
            onsets,
            song_key=song.song_key,
            difficulty=chart.difficulty,
            meter=chart.meter,
            target_density=chart.target_density,
            beat_mode=types.MODE_E2E,
            beat_times=grid.beat_times,
        )
        assert not stage_helpers.phase1_is_fully_cached(
            [song],
            modes=(types.MODE_E2E,),
            decoding=decoding,
            onset_model=model,
            cache=cache,
        )
        cache.save_hold_probs(
            np.array([0.1, 0.2, 0.3], dtype=np.float32),
            song_key=song.song_key,
            difficulty=chart.difficulty,
            meter=chart.meter,
            target_density=chart.target_density,
            beat_mode=types.MODE_E2E,
            beat_times=grid.beat_times,
        )
        assert not stage_helpers.phase1_is_fully_cached(
            [song],
            modes=(types.MODE_E2E,),
            decoding=decoding,
            onset_model=model,
            cache=cache,
        )
        cache.save_hold_end_probs(
            np.array([0.1, 0.2, 0.3], dtype=np.float32),
            song_key=song.song_key,
            difficulty=chart.difficulty,
            meter=chart.meter,
            target_density=chart.target_density,
            beat_mode=types.MODE_E2E,
            beat_times=grid.beat_times,
        )
        assert not stage_helpers.phase1_is_fully_cached(
            [song],
            modes=(types.MODE_E2E,),
            decoding=decoding,
            onset_model=model,
            cache=cache,
        )
        cache.save_jump_probs(
            np.array([0.1, 0.2, 0.3], dtype=np.float32),
            song_key=song.song_key,
            difficulty=chart.difficulty,
            meter=chart.meter,
            target_density=chart.target_density,
            beat_mode=types.MODE_E2E,
            beat_times=grid.beat_times,
        )
        assert not stage_helpers.phase1_is_fully_cached(
            [song],
            modes=(types.MODE_E2E,),
            decoding=decoding,
            onset_model=model,
            cache=cache,
            want_slot_grids=True,
        )
        cache.save_slot_prob_grid(
            np.zeros((8, 48), dtype=np.float32),
            song_key=song.song_key,
            difficulty=chart.difficulty,
            meter=chart.meter,
            target_density=chart.target_density,
            beat_mode=types.MODE_E2E,
            beat_times=grid.beat_times,
        )
        hits_before, misses_before = cache.cache_hits, cache.cache_misses
        assert stage_helpers.phase1_is_fully_cached(
            [song],
            modes=(types.MODE_E2E,),
            decoding=decoding,
            onset_model=model,
            cache=cache,
            want_slot_grids=True,
            want_stems48_44k=True,
        )
        assert (cache.cache_hits, cache.cache_misses) == (hits_before, misses_before)

        plain_dec = types.E2eDecodingConfig(
            selection_s1_hold_prior_alpha=0.0,
            s1_hold_end_alpha=0.0,
            selection_s1_jump_prior_alpha=0.0,
        )
        assert stage_helpers.phase1_is_fully_cached(
            [song],
            modes=(types.MODE_ORACLE_ONSETS,),
            decoding=plain_dec,
            onset_model=model,
            cache=cache,
        )

    fake_cuda = torch.device("cuda:0")
    plain_dec = types.E2eDecodingConfig()
    with (
        mock.patch.object(
            runtime, "resolve_device", return_value=fake_cuda, autospec=True
        ),
        mock.patch.object(
            stage_helpers, "phase1_is_fully_cached", return_value=True, autospec=True
        ),
        mock.patch.object(
            stage_helpers, "set_arrow_model_device", return_value=False, autospec=True
        ) as mock_set_arrow,
        mock.patch.object(
            stage_helpers, "set_onset_model_device", autospec=True
        ) as mock_set_onset,
        mock.patch.object(stage_helpers, "release_beat_this_cuda_cache", autospec=True),
        mock.patch.object(stage_helpers, "release_hdemucs_cuda_cache", autospec=True),
        mock.patch.object(watchdog, "release_cuda_stage_cache", autospec=True),
        mock.patch.object(
            stage_helpers,
            "resolve_phase1_for_songs",
            return_value=[(song, {types.MODE_E2E: grid}, {types.MODE_E2E: [onsets]})],
            autospec=True,
        ),
        mock.patch.object(
            stage_helpers, "group_phase2_superbatches", return_value=[], autospec=True
        ),
    ):
        e2e_eval.evaluate_e2e_pipeline(
            [song],
            model,
            model,
            modes=(types.MODE_E2E,),
            decoding=plain_dec,
            device=fake_cuda,
            cache_dir=tmp_path / "s1c",
            restore_onset_device=False,
        )
        cpu_calls = [c for c in mock_set_arrow.call_args_list if c.args[1] == "cpu"]
        assert cpu_calls == []
        cuda_onset_calls = [
            c for c in mock_set_onset.call_args_list if c.args[1] == fake_cuda
        ]
        assert cuda_onset_calls == []

        mock_set_arrow.reset_mock()
        mock_set_onset.reset_mock()
        e2e_eval.evaluate_e2e_decoding_sweep(
            [song],
            model,
            model,
            [plain_dec],
            modes=(types.MODE_E2E,),
            device=fake_cuda,
            cache_dir=tmp_path / "s1c",
            restore_onset_device=False,
        )
        cpu_calls_sw = [c for c in mock_set_arrow.call_args_list if c.args[1] == "cpu"]
        assert cpu_calls_sw == []
        cuda_onset_calls_sw = [
            c for c in mock_set_onset.call_args_list if c.args[1] == fake_cuda
        ]
        assert cuda_onset_calls_sw == []

    real_idx = tmp_path / "real_idx.json"
    real_idx.write_text("{}", encoding="utf-8")
    sig1 = multi_suite.compute_suite_run_signature(
        suite=multi_suite.SuiteSpec(name="s1", training_index_paths=(str(real_idx),)),
        split="val",
        exclude_normalized_ids=(),
        exclude_bundles=(),
        exclude_difficulties=(),
        max_songs=0,
        difficulties=None,
        modes=("e2e",),
        seeds=None,
        check_silence_fp=False,
        onset_paths=(str(real_idx),),
        onset_weights=(1.0,),
        onset_hold_weights=(1.0,),
        onset_jump_weights=(1.0,),
        onset_intro_weights=(1.0,),
        arrow_paths=(str(real_idx),),
        arrow_weights=(1.0,),
        arrow_blend_mode="probs",
        arrow_meta_stacker_path=None,
        selection_weight_int8=False,
        decoding=plain_dec,
        sweep_cfgs=None,
        run_name="s1",
    )
    assert len(sig1) == 32

    slot_dir = tmp_path / "slot_gate_multi"
    slot_sw_file = tmp_path / "slot_sw.json"
    slot_sw_file.write_text(
        json.dumps([{"selection_s1_slot_prob_gate": 0.4}]), encoding="utf-8"
    )
    with (
        mock.patch.object(wsl_gpu, "bootstrap_gpu_script", autospec=True),
        mock.patch.object(wsl_gpu, "guard_pytorch_gpu_job", autospec=True),
        mock.patch.object(
            runtime, "resolve_device", return_value=fake_cuda, autospec=True
        ),
        mock.patch.object(
            pretrained, "resolve_onset_model_path", return_value="o.pt", autospec=True
        ),
        mock.patch.object(
            pretrained, "resolve_arrow_model_path", return_value="a.pt", autospec=True
        ),
        mock.patch.object(
            stage1_inference,
            "load_onset_model_auto",
            return_value=model,
            autospec=True,
        ),
        mock.patch.object(
            generator, "load_arrow_model_auto", return_value=model, autospec=True
        ),
        mock.patch.object(
            e2e_eval, "load_e2e_song_groups", return_value=[song], autospec=True
        ),
        mock.patch.object(
            stage_helpers, "set_arrow_model_device", return_value=True, autospec=True
        ),
        mock.patch.object(
            stage_helpers, "set_onset_model_device", autospec=True
        ) as mock_slot_onset,
        mock.patch.object(watchdog, "release_cuda_stage_cache", autospec=True),
        mock.patch.object(
            stage1_inference,
            "predict_itgpt_pack_from_audio",
            side_effect=lambda *a, **kw: (
                {p.name: np.array([0.5, 1.0, 1.5]) for p in kw["difficulties"]},
                song.oracle_grid,
            ),
            autospec=True,
        ),
        mock.patch.object(
            e2e_eval,
            "evaluate_e2e_pipeline",
            return_value=_fake_report("s1", modes=("oracle_onsets",)),
            autospec=True,
        ),
        mock.patch.object(
            e2e_eval,
            "evaluate_e2e_decoding_sweep",
            return_value=[_fake_report("s1_0", modes=("oracle_onsets",))],
            autospec=True,
        ),
    ):
        assert (
            eval_cli_mod.main(
                [
                    "--suite_specs",
                    "s1=idx1.json",
                    "--suite_output_dir",
                    str(slot_dir),
                    "--modes",
                    "oracle_onsets",
                    "--cache_dir",
                    "none",
                    "--selection_s1_slot_prob_gate",
                    "0.4",
                ]
            )
            == 0
        )
        assert [c.args[1] for c in mock_slot_onset.call_args_list] == [fake_cuda, "cpu"]
        mock_slot_onset.reset_mock()
        assert (
            eval_cli_mod.main(
                [
                    "--suite_specs",
                    "s1=idx1.json",
                    "--suite_output_dir",
                    str(tmp_path / "slot_gate_sw"),
                    "--sweep_config",
                    str(slot_sw_file),
                    "--modes",
                    "oracle_onsets",
                    "--cache_dir",
                    "none",
                ]
            )
            == 0
        )
        assert [c.args[1] for c in mock_slot_onset.call_args_list] == [fake_cuda, "cpu"]
