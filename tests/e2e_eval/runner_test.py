from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet import beat_tracking, generator, runtime, ssl_features
from stepcovnet.e2e_eval import runner, stage1_cache, stage_helpers, types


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

    def test_evaluate_e2e_pipeline_long_seq_bucket_gates_inductor_on_bucket_count(
        self,
    ) -> None:
        grid = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 2.5, 0.5, dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        n_long = 1100
        long_times = np.linspace(0.1, 110.0, n_long, dtype=np.float64)

        def _make_long_song(idx: int) -> types.E2eSongGroup:
            chart = types.E2eChartGroundTruth(
                song_key=f"pack/long_s{idx}",
                normalized_id=f"long_s{idx}",
                difficulty="challenge",
                meter=12,
                gt_times_sec=long_times,
                gt_arrow_codes=np.ones((n_long,), dtype=np.int64),
                n_gt_beats=220,
                target_density=5.0,
                gt_beats=long_times * 2.0,
            )
            return types.E2eSongGroup(
                song_key=f"pack/long_s{idx}",
                normalized_id=f"long_s{idx}",
                audio_path=f"long_{idx}.ogg",
                oracle_grid=grid,
                gt_bpm=120.0,
                charts=(chart,),
            )

        song_a = _make_long_song(1)
        song_b = _make_long_song(2)
        ens_10 = type("_Ens10", (), {"members": list(range(10))})()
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
            # Singleton L=2048 super-batch (bucket_count=1) stays pure CUDAGraph even with 10-model ensemble.
            _ = runner.evaluate_e2e_pipeline(
                [song_a],
                onset_model=object(),
                arrow_model=ens_10,
                modes=(types.MODE_ORACLE_ONSETS,),
                run_name="long_singleton",
            )
            self.assertFalse(
                bool(decode_mock.call_args.kwargs["compile_step_inductor"])
            )

            # Explicit override=True still enables Inductor on singleton L=2048.
            _ = runner.evaluate_e2e_pipeline(
                [song_a],
                onset_model=object(),
                arrow_model=ens_10,
                decoding=types.E2eDecodingConfig(compile_step_inductor=True),
                modes=(types.MODE_ORACLE_ONSETS,),
                run_name="long_singleton_override",
            )
            self.assertTrue(bool(decode_mock.call_args.kwargs["compile_step_inductor"]))

            # Multi-superbatch L=2048 (bucket_count=2) auto-enables Inductor.
            decode_mock.reset_mock()
            _ = runner.evaluate_e2e_pipeline(
                [song_a, song_b],
                onset_model=object(),
                arrow_model=ens_10,
                modes=(types.MODE_ORACLE_ONSETS,),
                stage2_batch_size=1,
                run_name="long_multi_batch",
            )
            self.assertEqual(decode_mock.call_count, 2)
            self.assertTrue(
                all(
                    bool(call.kwargs["compile_step_inductor"])
                    for call in decode_mock.call_args_list
                )
            )

    def test_runner_forwards_s1_quiet_args_to_stage1_cache(self) -> None:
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
        cfg = types.E2eDecodingConfig(
            s1_quiet_rel_db=-18.0,
            s1_quiet_window_sec=0.35,
        )
        seen_fingerprints: list[str] = []
        orig_cls = stage1_cache.E2eStage1Cache

        def _capture_cache(*args, **kwargs):
            inst = orig_cls(*args, **kwargs)
            seen_fingerprints.append(inst.onset_fingerprint)
            return inst

        with (
            mock.patch.object(
                stage1_cache, "E2eStage1Cache", side_effect=_capture_cache
            ),
            mock.patch.object(
                generator, "preload_selection_audio_for_song", return_value=preloaded
            ),
            mock.patch.object(
                generator, "decode_pack_arrows_for_onsets", return_value=decoded
            ),
        ):
            runner.evaluate_e2e_pipeline(
                [song],
                onset_model=object(),
                arrow_model=object(),
                decoding=cfg,
                modes=(types.MODE_ORACLE_ONSETS,),
                onset_fingerprint="base_fp",
            )
            runner.evaluate_e2e_decoding_sweep(
                [song],
                onset_model=object(),
                arrow_model=object(),
                decoding_configs=[cfg],
                modes=(types.MODE_ORACLE_ONSETS,),
                onset_fingerprint="base_fp",
            )

        expected_fp = stage1_cache.extend_onset_fingerprint(
            "base_fp",
            s1_quiet_rel_db=-18.0,
            s1_quiet_window_sec=0.35,
        )
        self.assertEqual(seen_fingerprints, [expected_fp, expected_fp])
        self.assertNotEqual(expected_fp, "base_fp")

    def test_runner_finally_releases_ssl_before_restoring_arrow_on_phase1_error(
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
        cuda_dev = torch.device("cuda", 0)
        arrow_sentinel = object()

        for fn_name in ("evaluate_e2e_pipeline", "evaluate_e2e_decoding_sweep"):
            events: list[str] = []

            def _fake_set_arrow(model, target, events_log=events):
                assert model is arrow_sentinel
                if target == "cpu":
                    events_log.append("offload_arrow")
                    return True
                events_log.append(f"restore_arrow:{target}")
                return True

            def _fake_release_ssl(*, intentional=True, events_log=events):
                events_log.append(f"release_ssl:{intentional}")
                return 1

            with (
                mock.patch.object(runtime, "resolve_device", return_value=cuda_dev),
                mock.patch.object(
                    stage_helpers, "set_arrow_model_device", side_effect=_fake_set_arrow
                ),
                mock.patch.object(
                    stage_helpers,
                    "resolve_phase1_for_songs",
                    side_effect=RuntimeError("phase1 boom"),
                ),
                mock.patch.object(
                    ssl_features,
                    "release_cached_ssl_models",
                    side_effect=_fake_release_ssl,
                ),
                mock.patch("stepcovnet.e2e_eval.watchdog.release_cuda_stage_cache"),
                self.assertRaisesRegex(RuntimeError, "phase1 boom"),
            ):
                if fn_name == "evaluate_e2e_pipeline":
                    runner.evaluate_e2e_pipeline(
                        [song],
                        onset_model=object(),
                        arrow_model=arrow_sentinel,
                        modes=(types.MODE_E2E,),
                        device="cuda",
                    )
                else:
                    runner.evaluate_e2e_decoding_sweep(
                        [song],
                        onset_model=object(),
                        arrow_model=arrow_sentinel,
                        decoding_configs=[types.E2eDecodingConfig()],
                        modes=(types.MODE_E2E,),
                        device="cuda",
                    )
            self.assertEqual(
                events,
                ["offload_arrow", "release_ssl:True", f"restore_arrow:{cuda_dev}"],
                msg=fn_name,
            )
