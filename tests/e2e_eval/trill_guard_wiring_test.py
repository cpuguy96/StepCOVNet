from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet import beat_tracking, e2e_eval, generator
from stepcovnet.core import audio_metadata
from stepcovnet.e2e_eval import (
    cli as e2e_cli,
)
from stepcovnet.e2e_eval import eval_cli, eval_cli_helpers, superbatch
from stepcovnet.e2e_eval.sweeps import superbatch_sweep
from stepcovnet.generator import (
    arrow_models,
    pipeline,
    pipeline_pack,
    selection_audio,
)
from stepcovnet.generator import cli as gen_cli
from stepcovnet.generator import presets as gen_presets
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage2 import evaluation as selection_eval
from stepcovnet.stage2.evaluation import sampling


def _sample_song(
    song_key: str = "pack/song1",
    audio_path: str = "dummy.ogg",
) -> tuple[beat_tracking.BeatGrid, np.ndarray, e2e_eval.E2eSongGroup]:
    grid = beat_tracking.BeatGrid(
        beat_times=np.arange(0.0, 4.0, 0.5, dtype=np.float64),
        downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
        bpm=120.0,
        tracker=beat_tracking.TRACKER_BEAT_THIS,
    )
    gt_t = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)
    chart = e2e_eval.E2eChartGroundTruth(
        song_key=song_key,
        normalized_id=song_key.split("/")[-1],
        difficulty="challenge",
        meter=10,
        gt_times_sec=gt_t,
        gt_arrow_codes=np.array([64, 1, 64, 1], dtype=np.int64),
        n_gt_beats=8,
        target_density=1.0,
        gt_beats=grid.times_to_beats(gt_t),
    )
    song = e2e_eval.E2eSongGroup(
        song_key=song_key,
        normalized_id=song_key.split("/")[-1],
        audio_path=audio_path,
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=(chart,),
    )
    return grid, gt_t, song


def test_e2e_eval_cli_sweep_and_superbatch_trill_wiring(tmp_path: pathlib.Path) -> None:
    parser = eval_cli.build_parser()
    args_default = parser.parse_args(["--training_index_paths", "dummy.json"])
    assert args_default.selection_trill_penalty == pytest.approx(0.0)
    args_pos = parser.parse_args(
        ["--training_index_paths", "dummy.json", "--selection_trill_penalty", "1.25"]
    )
    assert args_pos.selection_trill_penalty == pytest.approx(1.25)
    eval_cli_helpers.validate_cli_args(parser, args_pos)
    args_bad = parser.parse_args(
        ["--training_index_paths", "dummy.json", "--selection_trill_penalty", "-0.5"]
    )
    with pytest.raises(SystemExit):
        eval_cli_helpers.validate_cli_args(parser, args_bad)

    sweep_path = tmp_path / "sweep.json"
    sweep_path.write_text(
        json.dumps(
            [{"selection_trill_penalty": 0.0}, {"selection_trill_penalty": 1.5}]
        ),
        encoding="utf-8",
    )
    cfgs = eval_cli_helpers.load_sweep_configs(
        str(sweep_path), e2e_eval.E2eDecodingConfig()
    )
    assert [c.selection_trill_penalty for c in cfgs] == [0.0, 1.5]
    assert superbatch_sweep.cand_decoding_overrides(cfgs[1])[
        "trill_penalty"
    ] == pytest.approx(1.5)

    bad_sweep = tmp_path / "bad_sweep.json"
    bad_sweep.write_text(
        json.dumps([{"selection_trill_penalty": -0.2}]), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="trill_penalty"):
        eval_cli_helpers.load_sweep_configs(
            str(bad_sweep), e2e_eval.E2eDecodingConfig()
        )

    grid, gt_t, song = _sample_song("pack/song1", "dummy.ogg")
    _, _, song2 = _sample_song("pack/song2", "dummy2.ogg")
    observed_cfgs: list[tuple[float, int, float]] = []

    def _fake_decode_pack(
        specs: Any, **kwargs: Any
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        del kwargs
        cfg = sampling.get_active_trill_guard()
        observed_cfgs.append((cfg.penalty, cfg.min_run, cfg.max_penalty))
        return [
            (np.asarray(s[0], dtype=np.float64), np.zeros(len(s[0]), dtype=np.int64))
            for s in specs
        ]

    timings = {"scoring_s": 0.0, "stage2_s": 0.0, "mode_elapsed:oracle_onsets": 0.0}
    with (
        sampling.trill_guard_scope(penalty=2.0, min_run=5, max_penalty=4.5),
        mock.patch.object(
            generator,
            "decode_pack_arrows_for_onsets",
            side_effect=_fake_decode_pack,
            autospec=True,
        ),
    ):
        for pen in (0.75, 0.0):
            superbatch.evaluate_song_with_decoding(
                song,
                modes=("oracle_onsets",),
                cfg=e2e_eval.E2eDecodingConfig(selection_trill_penalty=pen),
                seed_list=(42,),
                grids_by_mode={"oracle_onsets": grid},
                onsets_by_mode={"oracle_onsets": [gt_t]},
                preloaded=cast(Any, SimpleNamespace()),
                arrow_model=object(),
                timings=timings,
                records_by_mode={"oracle_onsets": []},
                counts_by_mode={"oracle_onsets": {"pack/song1": []}},
            )
        superbatch.evaluate_superbatch_with_decoding(
            [
                (song, {"oracle_onsets": grid}, {"oracle_onsets": [gt_t]}),
                (song2, {"oracle_onsets": grid}, {"oracle_onsets": [gt_t]}),
            ],
            modes=("oracle_onsets",),
            cfg=e2e_eval.E2eDecodingConfig(selection_trill_penalty=0.6),
            seed_list=(42,),
            preloaded_per_song=[
                cast(Any, SimpleNamespace()),
                cast(Any, SimpleNamespace()),
            ],
            arrow_model=object(),
            max_batch_size=4,
            timings=timings,
            records_by_mode={"oracle_onsets": []},
            counts_by_mode={"oracle_onsets": {"pack/song1": [], "pack/song2": []}},
        )
    assert observed_cfgs == [
        (pytest.approx(0.75), 5, pytest.approx(4.5)),
        (pytest.approx(0.0), 5, pytest.approx(4.5)),
        (pytest.approx(0.6), 5, pytest.approx(4.5)),
    ]

    captured_decoding: list[e2e_eval.E2eDecodingConfig] = []

    def _fake_eval_pipe(*args: Any, **kwargs: Any) -> dict[str, Any]:
        del args
        captured_decoding.append(kwargs["decoding"])
        return {
            "run_name": "test",
            "n_songs": 1,
            "n_charts": 1,
            "modes": {},
            "attribution": {},
        }

    with (
        mock.patch.object(e2e_cli.wsl_gpu, "bootstrap_gpu_script", autospec=True),
        mock.patch.object(e2e_cli.wsl_gpu, "guard_pytorch_gpu_job", autospec=True),
        mock.patch.object(
            e2e_cli.runtime,
            "resolve_device",
            return_value=torch.device("cpu"),
            autospec=True,
        ),
        mock.patch.object(
            e2e_cli.pretrained,
            "resolve_onset_model_path",
            return_value="onset.pt",
            autospec=True,
        ),
        mock.patch.object(
            e2e_cli.pretrained,
            "resolve_arrow_model_path",
            return_value="arrow.pt",
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "load_onset_model_auto",
            return_value=object(),
            autospec=True,
        ),
        mock.patch.object(
            generator,
            "load_arrow_model_auto",
            return_value=object(),
            autospec=True,
        ),
        mock.patch.object(
            e2e_eval,
            "load_e2e_song_groups",
            return_value=[song],
            autospec=True,
        ),
        mock.patch.object(
            e2e_eval,
            "evaluate_e2e_pipeline",
            side_effect=_fake_eval_pipe,
            autospec=True,
        ),
    ):
        rc = e2e_cli.main(
            [
                "--training_index_paths",
                "dummy.json",
                "--modes",
                "oracle_onsets",
                "--selection_trill_penalty",
                "1.35",
            ]
        )
    assert rc == 0
    assert len(captured_decoding) == 1
    assert captured_decoding[0].selection_trill_penalty == pytest.approx(1.35)


def test_generator_presets_cli_pipeline_and_solo_trill_wiring(
    tmp_path: pathlib.Path,
) -> None:
    assert "selection_trill_penalty" in gen_presets.VALID_DECODING_KEYS
    preset_file = tmp_path / "p.json"
    base_preset = {
        "schema_version": 1,
        "name": "test_trill",
        "stage1": {"models": [{"path": "s1.pt"}]},
        "stage2": {
            "models": [{"path": "s2.pt"}],
            "decoding": {"selection_trill_penalty": 1.1},
        },
    }
    preset_file.write_text(json.dumps(base_preset), encoding="utf-8")
    loaded = gen_presets.load_preset(preset_file)
    assert loaded.stage2.decoding["selection_trill_penalty"] == pytest.approx(1.1)

    base_preset["stage2"]["decoding"]["selection_trill_penalty"] = -0.3
    preset_file.write_text(json.dumps(base_preset), encoding="utf-8")
    with pytest.raises(ValueError, match="trill_penalty"):
        gen_presets.load_preset(preset_file)

    gen_args = gen_cli.PARSER.parse_args(
        ["--audio_path", "song.ogg", "--selection_trill_penalty", "0.9"]
    )
    assert gen_args.selection_trill_penalty == pytest.approx(0.9)
    with pytest.raises(SystemExit):
        gen_cli.main(
            [
                "--audio_path",
                "song.ogg",
                "--output_file",
                str(tmp_path / "out.sm"),
                "--selection_trill_penalty",
                "-0.1",
            ]
        )

    # Verify gen_cli.main forwards positive --selection_trill_penalty into generate_output_data
    gen_cli_captured: list[float] = []

    def _fake_gen_output(**kwargs: Any) -> Any:
        gen_cli_captured.append(float(kwargs["selection_trill_penalty"]))
        return SimpleNamespace(generate_txt_output=lambda: "")

    with (
        mock.patch.object(gen_cli.wsl_gpu, "guard_pytorch_gpu_job", autospec=True),
        mock.patch.object(
            gen_cli.runtime,
            "resolve_device",
            return_value=torch.device("cpu"),
            autospec=True,
        ),
        mock.patch.object(
            gen_cli.pretrained,
            "resolve_onset_model_path",
            return_value="onset.pt",
            autospec=True,
        ),
        mock.patch.object(
            gen_cli.pretrained,
            "resolve_arrow_model_path",
            return_value="arrow.pt",
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "load_onset_model_auto",
            return_value=object(),
            autospec=True,
        ),
        mock.patch.object(
            generator,
            "load_arrow_model_auto",
            return_value=object(),
            autospec=True,
        ),
        mock.patch.object(
            generator,
            "generate_output_data",
            side_effect=_fake_gen_output,
            autospec=True,
        ),
    ):
        rc_gen = gen_cli.main(
            [
                "--audio_path",
                "song.ogg",
                "--output_file",
                str(tmp_path / "out.txt"),
                "--selection_trill_penalty",
                "0.9",
            ]
        )
    assert rc_gen == 0
    assert gen_cli_captured == [pytest.approx(0.9)]

    with pytest.raises(ValueError, match="trill_penalty"):
        generator.generate_output_data(
            audio_path="song.ogg",
            onset_model=object(),
            arrow_model=object(),
            selection_trill_penalty=-0.25,
        )

    grid, gt_t, _ = _sample_song()
    seen_pipe_pen: list[tuple[str, float, int]] = []

    def _fake_pack_out(**kwargs: Any) -> Any:
        del kwargs
        cfg = sampling.get_active_trill_guard()
        seen_pipe_pen.append(("pack", cfg.penalty, cfg.min_run))
        return SimpleNamespace(title="ok")

    def _fake_single_notes(*args: Any, **kwargs: Any) -> list[Any]:
        del args, kwargs
        cfg = sampling.get_active_trill_guard()
        seen_pipe_pen.append(("single", cfg.penalty, cfg.min_run))
        return []

    dummy_preloaded = SimpleNamespace(
        sel_pair=(object(), object()),
        sel_ens=None,
        song_audio=None,
        song_audio_map=None,
    )
    with (
        sampling.trill_guard_scope(penalty=0.0, min_run=5),
        mock.patch.object(
            arrow_models, "is_itgpt_placement_model", return_value=True, autospec=True
        ),
        mock.patch.object(
            arrow_models,
            "unpack_selection_arrow_ensemble",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            arrow_models,
            "unpack_selection_arrow_model",
            return_value=(object(), object()),
            autospec=True,
        ),
        mock.patch.object(
            audio_metadata,
            "read_audio_metadata",
            return_value=audio_metadata.AudioMetadata(
                title="Song", artist="Artist", subtitle="", genre=""
            ),
            autospec=True,
        ),
        mock.patch.object(
            pipeline_pack,
            "generate_pack_output_data",
            side_effect=_fake_pack_out,
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "predict_itgpt_onsets_from_audio",
            return_value=(gt_t, grid),
            autospec=True,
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
            arrow_models,
            "model_device",
            return_value=torch.device("cpu"),
            autospec=True,
        ),
        mock.patch.object(
            generator,
            "preload_selection_audio_for_song",
            return_value=dummy_preloaded,
            autospec=True,
        ),
        mock.patch.object(
            pipeline,
            "predict_notes_for_onsets",
            side_effect=_fake_single_notes,
            autospec=True,
        ),
        mock.patch.object(
            pipeline,
            "safe_estimate_sample_preview",
            return_value=(0.0, 12.0),
            autospec=True,
        ),
    ):
        pipeline.generate_output_data(
            audio_path="song.ogg",
            onset_model=object(),
            arrow_model=object(),
            all_difficulties=True,
            selection_trill_penalty=1.1,
        )
        pipeline.generate_output_data(
            audio_path="song.ogg",
            onset_model=object(),
            arrow_model=object(),
            all_difficulties=False,
            selection_trill_penalty=0.85,
        )
    assert seen_pipe_pen == [("pack", 1.1, 5), ("single", 0.85, 5)]

    solo_seen: list[float] = []

    def _fake_solo_gen(*args: Any, **kwargs: Any) -> list[np.ndarray]:
        del args, kwargs
        solo_seen.append(sampling.get_active_trill_guard().penalty)
        return [np.array([64, 1, 64, 1], dtype=np.int64)]

    dummy_ch = SimpleNamespace(times_sec=gt_t, s1_slot_probs=None)
    solo_exp = SimpleNamespace(model=SimpleNamespace(model_type="itgpt"))
    solo_pair = (object(), solo_exp)
    solo_preloaded = SimpleNamespace(
        sel_pair=solo_pair,
        sel_ens=None,
        song_audio=None,
        song_audio_map=None,
    )
    with (
        sampling.trill_guard_scope(penalty=0.5),
        mock.patch.object(
            arrow_models,
            "unpack_selection_arrow_ensemble",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            arrow_models,
            "unpack_selection_arrow_model",
            return_value=solo_pair,
            autospec=True,
        ),
        mock.patch.object(
            selection_audio,
            "build_selection_chart_for_onsets",
            return_value=dummy_ch,
            autospec=True,
        ),
        mock.patch.object(
            selection_eval,
            "generate_charts_autoregressive_batched",
            side_effect=_fake_solo_gen,
            autospec=True,
        ),
        mock.patch.object(
            arrow_models,
            "model_device",
            return_value=torch.device("cpu"),
            autospec=True,
        ),
    ):
        for solo_ovr in ({"trill_penalty": 1.35}, {"trill_penalty": 0.0}, {}):
            generator.decode_pack_arrows_for_onsets(
                [(gt_t, "challenge", 10, 1.0)],
                arrow_model=solo_pair,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                preloaded_audio=cast(Any, solo_preloaded),
                selection_greedy=True,
                selection_rate_control=False,
                compile_selection_step=False,
                per_chart_decoding=[solo_ovr],
            )
    assert solo_seen == [
        pytest.approx(1.35),
        pytest.approx(0.0),
        pytest.approx(0.5),
    ]
