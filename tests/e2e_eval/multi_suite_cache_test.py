from __future__ import annotations

import json
import pathlib
from typing import Any
from unittest import mock

import numpy as np
import pytest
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

    # Unmocked phase1_is_fully_cached using real temp cache files on disk (s1c):
    # runner must NOT offload arrow_model to CPU or move onset_model to CUDA.
    fake_cuda = torch.device("cuda:0")
    plain_dec = types.E2eDecodingConfig()
    with (
        mock.patch.object(
            runtime, "resolve_device", return_value=fake_cuda, autospec=True
        ),
        mock.patch.object(
            stage1_inference,
            "onset_model_supports_hold_probs",
            return_value=False,
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "onset_model_supports_hold_end_probs",
            return_value=False,
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "onset_model_supports_jump_probs",
            return_value=False,
            autospec=True,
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
            onset_fingerprint="fp",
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
            onset_fingerprint="fp",
            restore_onset_device=False,
        )
        cpu_calls_sw = [c for c in mock_set_arrow.call_args_list if c.args[1] == "cpu"]
        assert cpu_calls_sw == []
        cuda_onset_calls_sw = [
            c for c in mock_set_onset.call_args_list if c.args[1] == fake_cuda
        ]
        assert cuda_onset_calls_sw == []

    # Check compute_suite_run_signature sensitivity across stat-tagged paths, weights, and seeds.
    real_idx = tmp_path / "real_idx.json"
    real_idx.write_text("{}", encoding="utf-8")
    planner_pt = tmp_path / "planner.pt"
    planner_pt.write_bytes(b"planner-v1")
    stacker_pt = tmp_path / "stacker.pt"
    stacker_pt.write_bytes(b"stacker-v1")
    sig_kw: dict[str, Any] = {
        "suite": multi_suite.SuiteSpec(
            name="s1", training_index_paths=(str(real_idx),)
        ),
        "split": "val",
        "exclude_normalized_ids": (),
        "exclude_bundles": (),
        "exclude_difficulties": (),
        "max_songs": 0,
        "difficulties": None,
        "modes": ("e2e",),
        "seeds": None,
        "check_silence_fp": False,
        "onset_paths": (str(real_idx),),
        "onset_weights": (1.0,),
        "onset_hold_weights": (1.0,),
        "onset_jump_weights": (1.0,),
        "onset_intro_weights": (1.0,),
        "arrow_paths": (str(real_idx),),
        "arrow_weights": (1.0,),
        "arrow_blend_mode": "probs",
        "arrow_meta_stacker_path": str(stacker_pt),
        "selection_weight_int8": False,
        "decoding": types.E2eDecodingConfig(
            selection_kind_planner_path=str(planner_pt)
        ),
        "sweep_cfgs": None,
        "run_name": "s1",
    }
    sig1 = multi_suite.compute_suite_run_signature(**sig_kw)
    assert len(sig1) == 32
    assert sig1 == multi_suite.compute_suite_run_signature(**{**sig_kw, "seeds": []})
    assert sig1 != multi_suite.compute_suite_run_signature(
        **{**sig_kw, "onset_intro_weights": (0.5,)}
    )
    assert sig1 != multi_suite.compute_suite_run_signature(
        **{**sig_kw, "selection_weight_int8": True}
    )
    planner_pt.write_bytes(b"planner-v2-longer")
    sig_planner = multi_suite.compute_suite_run_signature(**sig_kw)
    assert sig_planner != sig1
    stacker_pt.write_bytes(b"stacker-v2-longer")
    sig_stacker = multi_suite.compute_suite_run_signature(**sig_kw)
    assert sig_stacker != sig_planner
    real_idx.write_text('{"changed": true}', encoding="utf-8")
    assert multi_suite.compute_suite_run_signature(**sig_kw) != sig_stacker

    # 2-suite CUDA + selection_s1_slot_prob_gate > 0:
    # (1) uncached offloads Stage-2 -> runs Stage-1 on CUDA -> returns Stage-1 to CPU & Stage-2 to CUDA
    # (2) cached slot_probs on disk performs ZERO Stage-2 offloads & ZERO Stage-1 CUDA moves
    # (3) error with offloaded_s2=False still returns Stage-1 to CPU in finally.
    slot_dir = tmp_path / "slot_gate_multi"
    slot_sw_file = tmp_path / "slot_sw.json"
    slot_sw_file.write_text(
        json.dumps([{"selection_s1_slot_prob_gate": 0.4}]), encoding="utf-8"
    )
    slot_cache_dir = tmp_path / "slot_disk_cache"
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
        ) as mock_slot_arrow,
        mock.patch.object(
            stage_helpers, "set_onset_model_device", autospec=True
        ) as mock_slot_onset,
        mock.patch.object(watchdog, "release_cuda_stage_cache", autospec=True),
        mock.patch.object(
            stage1_inference,
            "predict_itgpt_pack_from_audio",
            side_effect=lambda *a, **kw: (
                kw["out_slot_probs"].update(
                    {
                        p.name: np.array([0.8, 0.9, 0.7], dtype=np.float32)
                        for p in kw["difficulties"]
                    }
                )
                or {p.name: np.array([0.5, 1.0, 1.5]) for p in kw["difficulties"]},
                song.oracle_grid,
            ),
            autospec=True,
        ) as mock_predict_pack,
        mock.patch.object(
            e2e_eval,
            "evaluate_e2e_pipeline",
            return_value=_fake_report("s1", modes=("oracle_onsets",)),
            autospec=True,
        ),
        mock.patch.object(
            e2e_eval,
            "evaluate_e2e_decoding_sweep",
            side_effect=lambda *a, **kw: [
                _fake_report(f"{kw['run_name_prefix']}_0", modes=("oracle_onsets",))
            ],
            autospec=True,
        ),
    ):
        assert (
            eval_cli_mod.main(
                [
                    "--suite_specs",
                    "s1=idx1.json",
                    "s2=idx2.json",
                    "--suite_output_dir",
                    str(slot_dir),
                    "--modes",
                    "oracle_onsets",
                    "--cache_dir",
                    str(slot_cache_dir),
                    "--selection_s1_slot_prob_gate",
                    "0.4",
                ]
            )
            == 0
        )
        # Suite 1 missed slot_probs cache -> offloaded S2, ran S1 on CUDA, saved slot_probs!
        # Suite 2 HIT the real slot_probs disk cache -> ZERO S2 offload and ZERO S1 CUDA move!
        assert [c.args[1] for c in mock_slot_onset.call_args_list] == [fake_cuda, "cpu"]
        assert [c.args[1] for c in mock_slot_arrow.call_args_list] == ["cpu", fake_cuda]

        # Sweep run against already-populated slot_cache_dir -> ZERO offloads & ZERO S1 moves!
        mock_slot_onset.reset_mock()
        mock_slot_arrow.reset_mock()
        assert (
            eval_cli_mod.main(
                [
                    "--suite_specs",
                    "s1=idx1.json",
                    "s2=idx2.json",
                    "--suite_output_dir",
                    str(tmp_path / "slot_gate_sw"),
                    "--sweep_config",
                    str(slot_sw_file),
                    "--modes",
                    "oracle_onsets",
                    "--cache_dir",
                    str(slot_cache_dir),
                ]
            )
            == 0
        )
        assert mock_slot_onset.call_args_list == []
        assert mock_slot_arrow.call_args_list == []

        # Uncached sweep error with offloaded_s2=False still restores onset_model to CPU!
        mock_slot_arrow.return_value = False
        mock_predict_pack.side_effect = RuntimeError("boom")
        with pytest.raises(RuntimeError, match="boom"):
            eval_cli_mod.main(
                [
                    "--suite_specs",
                    "s1=idx1.json",
                    "--suite_output_dir",
                    str(tmp_path / "slot_gate_err"),
                    "--sweep_config",
                    str(slot_sw_file),
                    "--modes",
                    "oracle_onsets",
                    "--cache_dir",
                    "none",
                ]
            )
        assert [c.args[1] for c in mock_slot_onset.call_args_list] == [fake_cuda, "cpu"]
        # Error with offloaded_s2=True also restores arrow_model to CUDA in finally.
        mock_slot_arrow.reset_mock()
        mock_slot_onset.reset_mock()
        mock_slot_arrow.return_value = True
        with pytest.raises(RuntimeError, match="boom"):
            eval_cli_mod.main(
                [
                    "--suite_specs",
                    "s1=idx1.json",
                    "--suite_output_dir",
                    str(tmp_path / "slot_gate_err2"),
                    "--sweep_config",
                    str(slot_sw_file),
                    "--modes",
                    "oracle_onsets",
                    "--cache_dir",
                    "none",
                ]
            )
        assert [c.args[1] for c in mock_slot_arrow.call_args_list] == [
            "cpu",
            fake_cuda,
        ]
        # Direct _slot_probs_are_fully_cached check for missing e2e grid.
        assert not eval_cli_mod._slot_probs_are_fully_cached(
            [song],
            modes=(types.MODE_E2E,),
            decoding=plain_dec,
            onset_model=model,
            cache_dir=str(slot_cache_dir),
            onset_fingerprint="fp",
        )
        # Coverage for missing slot_probs on e2e mode after grid exists.
        e2e_c = stage1_cache.E2eStage1Cache(slot_cache_dir, onset_fingerprint="fp")
        e2e_c.save_grid(
            song.oracle_grid,
            song_key=song.song_key,
            beat_mode=types.MODE_E2E,
            beat_tracker=plain_dec.beat_tracker,
            snap_beats=plain_dec.snap_beats,
        )
        assert not eval_cli_mod._slot_probs_are_fully_cached(
            [song],
            modes=(types.MODE_E2E,),
            decoding=plain_dec,
            onset_model=model,
            cache_dir=str(slot_cache_dir),
            onset_fingerprint="fp",
        )

    # Verify _write_sweep_reports writes per-candidate JSONs BEFORE sweep_ranked.json.
    write_order: list[str] = []
    orig_atomic = multi_suite.atomic_write_json

    def _spy_atomic(path: pathlib.Path, payload: Any) -> None:
        write_order.append(path.name)
        orig_atomic(path, payload)

    with mock.patch.object(
        multi_suite, "atomic_write_json", side_effect=_spy_atomic, autospec=True
    ):
        eval_cli_mod._write_sweep_reports(
            tmp_path / "order_sw" / "sweep_ranked.json",
            [_fake_report("c0"), _fake_report("c1")],
            run_signature="sig_ord",
        )
    assert write_order == ["eval_e2e_c0.json", "eval_e2e_c1.json", "sweep_ranked.json"]
