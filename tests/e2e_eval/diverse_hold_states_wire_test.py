from __future__ import annotations

from unittest import mock

import numpy as np
from torch import nn

from stepcovnet import beat_tracking
from stepcovnet.e2e_eval import eval_cli as e2e_eval_cli
from stepcovnet.e2e_eval import superbatch, types
from stepcovnet.e2e_eval.sweeps import superbatch_sweep
from stepcovnet.generator import (
    arrow_models,
    selection_audio,
)
from stepcovnet.generator import (
    cli as generator_cli,
)
from stepcovnet.generator import (
    pipeline as generator_pipeline,
)
from stepcovnet.stage2 import config as selection_config
from stepcovnet.stage2 import evaluation as selection_eval


def test_cli_parses_selection_hold_lookahead_diverse_hold_states() -> None:
    e2e_parser = e2e_eval_cli.build_parser()
    e2e_default = e2e_parser.parse_args(["--training_index_paths", "dummy.json"])
    assert e2e_default.selection_hold_lookahead_diverse_hold_states is False
    e2e_set = e2e_parser.parse_args(
        [
            "--training_index_paths",
            "dummy.json",
            "--selection_hold_lookahead_diverse_hold_states",
        ]
    )
    assert e2e_set.selection_hold_lookahead_diverse_hold_states is True

    gen_default = generator_cli.PARSER.parse_args(
        ["--audio_path", "song.ogg", "--output_file", "out.sm"]
    )
    assert gen_default.selection_hold_lookahead_diverse_hold_states is False
    gen_set = generator_cli.PARSER.parse_args(
        [
            "--audio_path",
            "song.ogg",
            "--output_file",
            "out.sm",
            "--selection_hold_lookahead_diverse_hold_states",
        ]
    )
    assert gen_set.selection_hold_lookahead_diverse_hold_states is True

    default_ovr = superbatch_sweep.cand_decoding_overrides(types.E2eDecodingConfig())
    assert default_ovr["diverse_hold_states"] is False
    set_ovr = superbatch_sweep.cand_decoding_overrides(
        types.E2eDecodingConfig(selection_hold_lookahead_diverse_hold_states=True)
    )
    assert set_ovr["diverse_hold_states"] is True


def test_superbatch_and_generator_forward_diverse_hold_states() -> None:
    exp = selection_config.SelectionExperimentConfig(
        dataset=selection_config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="none",
        ),
        model=selection_config.SelectionModelConfig(),
        run=selection_config.SelectionRunConfig(),
    )
    wrap = arrow_models.SelectionArrowModelWrapper(
        model=nn.Linear(4, 4), experiment=exp
    )
    ens = arrow_models.SelectionEnsembleArrowModelWrapper(
        members=(wrap, wrap), weights=(0.5, 0.5), blend_mode="logits"
    )
    audio_key = selection_audio.selection_audio_cache_key(exp)
    preloaded = selection_audio.PreloadedSelectionAudio(
        sel_pair=None,
        sel_ens=ens,
        song_audio=None,
        song_audio_map={audio_key: None},
    )
    grid = beat_tracking.BeatGrid(
        beat_times=np.arange(0.0, 2.5, 0.5, dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    chart = types.E2eChartGroundTruth(
        song_key="pack/s",
        normalized_id="s",
        difficulty="challenge",
        meter=10,
        gt_times_sec=np.array([0.5, 1.0], dtype=np.float64),
        gt_arrow_codes=np.array([1, 4], dtype=np.int64),
        n_gt_beats=5,
        target_density=0.5,
        gt_beats=np.array([1.0, 2.0], dtype=np.float64),
    )
    song = types.E2eSongGroup(
        song_key="pack/s",
        normalized_id="s",
        audio_path="s.ogg",
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=(chart,),
    )

    batched_calls: list[dict[str, object]] = []

    def _fake_batched(
        _loaded_models: object,
        charts_per_chart: list[list[object]],
        _weights: object,
        **kwargs: object,
    ) -> list[np.ndarray]:
        batched_calls.append(kwargs)
        return [np.array([1, 4], dtype=np.int64) for _ in charts_per_chart]

    with mock.patch.object(
        selection_eval,
        "generate_charts_ensemble_autoregressive_batched",
        side_effect=_fake_batched,
        autospec=True,
    ):
        for flag in (False, True):
            timings = {"stage2_s": 0.0, "scoring_s": 0.0, "mode_elapsed:e2e": 0.0}
            records: dict[str, list[dict[str, object]]] = {"e2e": []}
            counts: dict[str, dict[str, list[tuple[int, float, int]]]] = {
                "e2e": {"pack/s": []}
            }
            superbatch.evaluate_superbatch_with_decoding(
                [(song, {"e2e": grid}, {"e2e": [np.array([0.5, 1.0])]})],
                modes=("e2e",),
                cfg=types.E2eDecodingConfig(
                    selection_hold_lookahead=2,
                    selection_mbr_beam=4,
                    selection_hold_lookahead_diverse_hold_states=flag,
                ),
                seed_list=(42,),
                preloaded_per_song=[preloaded],
                arrow_model=ens,
                max_batch_size=8,
                timings=timings,
                records_by_mode=records,  # type: ignore[arg-type]
                counts_by_mode=counts,
            )

    assert len(batched_calls) == 2
    assert batched_calls[0]["diverse_hold_states"] is False
    assert batched_calls[1]["diverse_hold_states"] is True

    single_calls: list[dict[str, object]] = []

    def _fake_single(
        _loaded_models: object,
        _chart_variants: object,
        _weights: object,
        **kwargs: object,
    ) -> np.ndarray:
        single_calls.append(kwargs)
        return np.array([1, 4], dtype=np.int64)

    with mock.patch.object(
        selection_eval,
        "generate_chart_ensemble_autoregressive",
        side_effect=_fake_single,
        autospec=True,
    ):
        generator_pipeline.predict_notes_for_onsets(
            np.array([0.5, 1.0], dtype=np.float64),
            sel_pair=None,
            sel_ens=ens,
            selection_song_audio=None,
            selection_song_audio_map={audio_key: None},
            audio_path="s.ogg",
            bpm=120,
            beat_grid=grid,
            difficulty="challenge",
            meter=10,
            target_density=0.5,
            selection_greedy=False,
            selection_temperature=1.0,
            selection_top_p=0.95,
            selection_kind_preserving_top_p=True,
            selection_hold_bias=0.0,
            selection_rep_penalty=1.07,
            selection_rate_control=True,
            selection_hold_lookahead=2,
            selection_mbr_beam=4,
            selection_hold_lookahead_diverse_hold_states=True,
            seed=42,
        )

    assert len(single_calls) == 1
    assert single_calls[0]["diverse_hold_states"] is True
