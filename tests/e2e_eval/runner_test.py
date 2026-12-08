from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from stepcovnet import beat_tracking, generator, ssl_features
from stepcovnet.e2e_eval import runner, types


class RunnerTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in runner.__all__))
        for sym in runner.__all__:
            self.assertTrue(hasattr(runner, sym), sym)

    def test_evaluate_e2e_pipeline_oracle_onsets_mocked(self) -> None:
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
        preloaded = generator.PreloadedSelectionAudio(
            sel_pair=None,
            sel_ens=None,
            song_audio=None,
            song_audio_map=None,
        )
        decoded = [
            (np.array([0.5, 1.0], dtype=np.float64), np.array([1, 4], dtype=np.int64))
        ]
        with (
            mock.patch.object(
                generator, "preload_selection_audio_for_song", return_value=preloaded
            ),
            mock.patch.object(
                generator, "decode_pack_arrows_for_onsets", return_value=decoded
            ),
            mock.patch.object(
                ssl_features, "release_cached_ssl_models", return_value=0
            ) as mock_release_ssl,
        ):
            report = runner.evaluate_e2e_pipeline(
                [song],
                onset_model=object(),
                arrow_model=object(),
                modes=(types.MODE_ORACLE_ONSETS,),
                run_name="unit",
            )
        mock_release_ssl.assert_called_once_with(intentional=True)
        self.assertEqual(report["schema_version"], types.SCHEMA_VERSION)
        self.assertEqual(report["n_songs"], 1)
        self.assertIn(types.MODE_ORACLE_ONSETS, report["modes"])

    def test_evaluate_e2e_decoding_sweep_packs_superbatch_with_per_chart_decoding(
        self,
    ) -> None:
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
        preloaded = generator.PreloadedSelectionAudio(
            sel_pair=None,
            sel_ens=None,
            song_audio=None,
            song_audio_map=None,
        )
        cfgs = [
            types.E2eDecodingConfig(
                selection_hold_bias=0.0,
                selection_crossover_penalty=1.0,
                selection_crossover_deadband=0.0,
                selection_s1_hold_rate_control=0.0,
                selection_s1_hold_rc_gate=0.0,
            ),
            types.E2eDecodingConfig(
                selection_hold_bias=0.5,
                selection_crossover_penalty=-0.5,
                selection_crossover_deadband=1.25,
                selection_s1_hold_rate_control=0.75,
                selection_s1_hold_rc_gate=0.05,
            ),
        ]

        def _fake_decode(chart_specs, **kwargs):
            ovrs = kwargs.get("per_chart_decoding")
            assert ovrs is not None and len(ovrs) == len(chart_specs)
            assert ovrs[0]["crossover_penalty"] == 1.0
            assert ovrs[0]["crossover_deadband"] == 0.0
            assert ovrs[0]["s1_hold_rate_control"] == 0.0
            assert ovrs[0]["s1_hold_rc_gate"] == 0.0
            assert ovrs[1]["crossover_penalty"] == -0.5
            assert ovrs[1]["crossover_deadband"] == 1.25
            assert ovrs[1]["s1_hold_rate_control"] == 0.75
            assert ovrs[1]["s1_hold_rc_gate"] == 0.05
            out = []
            for spec, ov in zip(chart_specs, ovrs, strict=True):
                code_val = 2 if float(ov["hold_start_bias"]) > 0.0 else 1
                out.append(
                    (
                        np.asarray(spec[0], dtype=np.float64),
                        np.full(len(spec[0]), code_val, dtype=np.int64),
                    )
                )
            return out

        with (
            mock.patch.object(
                generator, "preload_selection_audio_for_song", return_value=preloaded
            ),
            mock.patch.object(
                generator, "decode_pack_arrows_for_onsets", side_effect=_fake_decode
            ) as decode_mock,
            mock.patch.object(
                ssl_features, "release_cached_ssl_models", return_value=0
            ) as mock_release_ssl,
        ):
            reports = runner.evaluate_e2e_decoding_sweep(
                [song],
                onset_model=object(),
                arrow_model=object(),
                decoding_configs=cfgs,
                modes=(types.MODE_ORACLE_ONSETS,),
                run_name_prefix="sweep_unit",
            )
        mock_release_ssl.assert_called_once_with(intentional=True)
        self.assertEqual(len(reports), 2)
        self.assertEqual(decode_mock.call_count, 1)
        self.assertEqual(reports[0]["decoding"]["selection_hold_bias"], 0.0)
        self.assertEqual(reports[1]["decoding"]["selection_hold_bias"], 0.5)
        self.assertGreater(
            reports[1]["modes"][types.MODE_ORACLE_ONSETS]["hold_start_rate"],
            reports[0]["modes"][types.MODE_ORACLE_ONSETS]["hold_start_rate"],
        )

    def test_evaluate_e2e_pipeline_long_seq_bucket_enables_inductor(self) -> None:
        grid = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 2.5, 0.5, dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        n_long = 1100
        long_times = np.linspace(0.1, 110.0, n_long, dtype=np.float64)
        chart = types.E2eChartGroundTruth(
            song_key="pack/long_s",
            normalized_id="long_s",
            difficulty="challenge",
            meter=12,
            gt_times_sec=long_times,
            gt_arrow_codes=np.ones((n_long,), dtype=np.int64),
            n_gt_beats=220,
            target_density=5.0,
            gt_beats=long_times * 2.0,
        )
        song = types.E2eSongGroup(
            song_key="pack/long_s",
            normalized_id="long_s",
            audio_path="long.ogg",
            oracle_grid=grid,
            gt_bpm=120.0,
            charts=(chart,),
        )
        preloaded = generator.PreloadedSelectionAudio(
            sel_pair=None,
            sel_ens=None,
            song_audio=None,
            song_audio_map=None,
        )
        decoded = [(long_times, np.ones((n_long,), dtype=np.int64))]
        with (
            mock.patch.object(
                generator, "preload_selection_audio_for_song", return_value=preloaded
            ),
            mock.patch.object(
                generator, "decode_pack_arrows_for_onsets", return_value=decoded
            ) as decode_mock,
        ):
            _ = runner.evaluate_e2e_pipeline(
                [song],
                onset_model=object(),
                arrow_model=object(),
                modes=(types.MODE_ORACLE_ONSETS,),
                run_name="long_unit",
            )
        self.assertTrue(bool(decode_mock.call_args.kwargs["compile_step_inductor"]))
