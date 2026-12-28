from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet import beat_tracking, generator, runtime
from stepcovnet.e2e_eval import runner, stage1_cache, stage_helpers, types
from stepcovnet.ssl import features as ssl_features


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
        with (
            mock.patch.object(
                generator,
                "preload_selection_audio_for_song",
                return_value=preloaded,
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                side_effect=lambda specs, **_kw: [
                    (
                        np.array([0.5, 1.0], dtype=np.float64),
                        np.array([1, 4], dtype=np.int64),
                    )
                    for _ in specs
                ],
                autospec=True,
            ),
            mock.patch.object(
                ssl_features,
                "release_cached_ssl_models",
                return_value=0,
                autospec=True,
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
                generator,
                "preload_selection_audio_for_song",
                return_value=preloaded,
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                side_effect=_fake_decode,
                autospec=True,
            ) as decode_mock,
            mock.patch.object(
                ssl_features,
                "release_cached_ssl_models",
                return_value=0,
                autospec=True,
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

        def _make_song(idx: int, n_steps: int) -> types.E2eSongGroup:
            times = np.linspace(0.1, 110.0, n_steps, dtype=np.float64)
            chart = types.E2eChartGroundTruth(
                song_key=f"pack/long_s{idx}_{n_steps}",
                normalized_id=f"long_s{idx}_{n_steps}",
                difficulty="challenge",
                meter=12,
                gt_times_sec=times,
                gt_arrow_codes=np.ones((n_steps,), dtype=np.int64),
                n_gt_beats=220,
                target_density=5.0,
                gt_beats=times * 2.0,
            )
            return types.E2eSongGroup(
                song_key=f"pack/long_s{idx}_{n_steps}",
                normalized_id=f"long_s{idx}_{n_steps}",
                audio_path=f"long_{idx}.ogg",
                oracle_grid=grid,
                gt_bpm=120.0,
                charts=(chart,),
            )

        song_1536_a = _make_song(1, 1100)
        song_1536_b = _make_song(2, 1100)
        song_2048_a = _make_song(1, 1600)
        song_2048_b = _make_song(2, 1600)
        ens_10 = type("_Ens10", (), {"members": list(range(10))})()
        preloaded = generator.PreloadedSelectionAudio(
            sel_pair=None,
            sel_ens=None,
            song_audio=None,
            song_audio_map=None,
        )

        def _fake_decode(chart_specs, **_kwargs):
            return [
                (
                    np.asarray(spec[0], dtype=np.float64),
                    np.ones((len(spec[0]),), dtype=np.int64),
                )
                for spec in chart_specs
            ]

        seen_gates: list[tuple[int, int, int | None]] = []
        orig_gate = stage_helpers.should_compile_step_inductor

        def _spy_gate(b_len: int, b_cnt: int, **kwargs: object) -> bool:
            seen_gates.append((b_len, b_cnt, kwargs.get("total_steps")))  # type: ignore[arg-type]
            return orig_gate(b_len, b_cnt, **kwargs)  # type: ignore[arg-type]

        with (
            mock.patch.object(
                generator,
                "preload_selection_audio_for_song",
                return_value=preloaded,
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                side_effect=_fake_decode,
                autospec=True,
            ) as decode_mock,
            mock.patch.object(
                stage_helpers,
                "should_compile_step_inductor",
                side_effect=_spy_gate,
                autospec=True,
            ),
        ):
            # Singleton L=1536 super-batch stays pure CUDAGraph even with 10-model ensemble.
            _ = runner.evaluate_e2e_pipeline(
                [song_1536_a],
                onset_model=object(),
                arrow_model=ens_10,
                modes=(types.MODE_ORACLE_ONSETS,),
                run_name="long_singleton_1536",
            )
            self.assertEqual(seen_gates[-1], (1536, 1, 1100))
            self.assertFalse(
                bool(decode_mock.call_args.kwargs["compile_step_inductor"])
            )

            # Explicit override=True still enables Inductor on singleton L=1536.
            _ = runner.evaluate_e2e_pipeline(
                [song_1536_a],
                onset_model=object(),
                arrow_model=ens_10,
                decoding=types.E2eDecodingConfig(compile_step_inductor=True),
                modes=(types.MODE_ORACLE_ONSETS,),
                run_name="long_singleton_override",
            )
            self.assertTrue(bool(decode_mock.call_args.kwargs["compile_step_inductor"]))

            # 2 x 1100 steps in L=1536: eager for single-model (2200 < 4096), compiled for 10-model (2200*4 >= 8192).
            decode_mock.reset_mock()
            _ = runner.evaluate_e2e_pipeline(
                [song_1536_a, song_1536_b],
                onset_model=object(),
                arrow_model=object(),
                modes=(types.MODE_ORACLE_ONSETS,),
                stage2_batch_size=1,
                run_name="mid_multi_batch_1536_single",
            )
            self.assertEqual(decode_mock.call_count, 2)
            self.assertFalse(
                any(
                    bool(call.kwargs["compile_step_inductor"])
                    for call in decode_mock.call_args_list
                )
            )

            # 2 x 900 steps (1800 * 4 = 7200 < 8192) stays pure CUDAGraph even for 10-model.
            decode_mock.reset_mock()
            _ = runner.evaluate_e2e_pipeline(
                [_make_song(i, 900) for i in range(2)],
                onset_model=object(),
                arrow_model=ens_10,
                modes=(types.MODE_ORACLE_ONSETS,),
                stage2_batch_size=1,
                run_name="small_multi_batch_900x2",
            )
            self.assertEqual(decode_mock.call_count, 2)
            self.assertFalse(
                any(
                    bool(call.kwargs["compile_step_inductor"])
                    for call in decode_mock.call_args_list
                )
            )

            # Multi-superbatch L=2048 (2 x 1600 = 3200 >= 3072) auto-enables Inductor.
            decode_mock.reset_mock()
            _ = runner.evaluate_e2e_pipeline(
                [song_2048_a, song_2048_b],
                onset_model=object(),
                arrow_model=ens_10,
                modes=(types.MODE_ORACLE_ONSETS,),
                stage2_batch_size=1,
                run_name="long_multi_batch_2048",
            )
            self.assertEqual(decode_mock.call_count, 2)
            self.assertTrue(
                all(
                    bool(call.kwargs["compile_step_inductor"])
                    for call in decode_mock.call_args_list
                )
            )

            # 3 x 800 steps in L=1024 (2400 < 4096): both single-model and 10-model stay eager.
            decode_mock.reset_mock()
            _ = runner.evaluate_e2e_pipeline(
                [_make_song(i, 800) for i in range(3)],
                onset_model=object(),
                arrow_model=object(),
                modes=(types.MODE_ORACLE_ONSETS,),
                stage2_batch_size=1,
                run_name="single_3x800",
            )
            self.assertFalse(
                any(
                    bool(call.kwargs["compile_step_inductor"])
                    for call in decode_mock.call_args_list
                )
            )

            decode_mock.reset_mock()
            _ = runner.evaluate_e2e_pipeline(
                [_make_song(i, 800) for i in range(3)],
                onset_model=object(),
                arrow_model=ens_10,
                modes=(types.MODE_ORACLE_ONSETS,),
                stage2_batch_size=1,
                run_name="ood_like_3x800",
            )
            self.assertFalse(
                any(
                    bool(call.kwargs["compile_step_inductor"])
                    for call in decode_mock.call_args_list
                )
            )

            decode_mock.reset_mock()
            _ = runner.evaluate_e2e_pipeline(
                [_make_song(i, 900) for i in range(5)],
                onset_model=object(),
                arrow_model=ens_10,
                modes=(types.MODE_ORACLE_ONSETS,),
                stage2_batch_size=1,
                run_name="id_like_5x900",
            )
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
                stage1_cache,
                "E2eStage1Cache",
                side_effect=_capture_cache,
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "preload_selection_audio_for_song",
                return_value=preloaded,
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                side_effect=lambda specs, **_kw: [
                    (
                        np.array([0.5, 1.0], dtype=np.float64),
                        np.array([1, 4], dtype=np.int64),
                    )
                    for _ in specs
                ],
                autospec=True,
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
                mock.patch.object(
                    runtime, "resolve_device", return_value=cuda_dev, autospec=True
                ),
                mock.patch.object(
                    stage_helpers,
                    "set_arrow_model_device",
                    side_effect=_fake_set_arrow,
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers,
                    "resolve_phase1_for_songs",
                    side_effect=RuntimeError("phase1 boom"),
                    autospec=True,
                ),
                mock.patch.object(
                    ssl_features,
                    "release_cached_ssl_models",
                    side_effect=_fake_release_ssl,
                    autospec=True,
                ),
                mock.patch(
                    "stepcovnet.e2e_eval.watchdog.release_cuda_stage_cache",
                    autospec=True,
                ),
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

            # Case 2: set_arrow_model_device returns False (arrow never offloaded) and
            # Phase-1 fails -> finally offloads onset & releases caches without restoring arrow.
            arrow_calls: list[object] = []
            with (
                mock.patch.object(
                    runtime, "resolve_device", return_value=cuda_dev, autospec=True
                ),
                mock.patch.object(
                    stage_helpers,
                    "set_arrow_model_device",
                    side_effect=lambda _m, target, log=arrow_calls: (
                        log.append(target) or False
                    ),
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers, "set_onset_model_device", autospec=True
                ),
                mock.patch.object(
                    stage_helpers,
                    "resolve_phase1_for_songs",
                    side_effect=RuntimeError("phase1 boom no arrow offload"),
                    autospec=True,
                ),
                mock.patch.object(
                    ssl_features,
                    "release_cached_ssl_models",
                    return_value=0,
                    autospec=True,
                ),
                mock.patch(
                    "stepcovnet.e2e_eval.watchdog.release_cuda_stage_cache",
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "phase1 boom no arrow offload"),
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
            self.assertEqual(arrow_calls, ["cpu"], msg=fn_name)

            # Case 3: Failure during handoff AFTER offloaded_stage1=True (before
            # offloaded_stage2=False) skips duplicate onset offload and restores arrow.
            onset_targets: list[object] = []
            hdemucs_calls = {"n": 0}

            def _fail_first_hdemucs(cnt=hdemucs_calls) -> int:
                cnt["n"] += 1
                if cnt["n"] == 1:
                    raise RuntimeError("hdemucs cleanup boom")
                return 0

            with (
                mock.patch.object(
                    runtime, "resolve_device", return_value=cuda_dev, autospec=True
                ),
                mock.patch.object(
                    stage_helpers,
                    "set_arrow_model_device",
                    return_value=True,
                    autospec=True,
                ) as mock_arrow_handoff,
                mock.patch.object(
                    stage_helpers,
                    "set_onset_model_device",
                    side_effect=lambda _m, target, log=onset_targets: (
                        log.append(target) or True
                    ),
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers,
                    "resolve_phase1_for_songs",
                    return_value=[
                        (
                            song,
                            {types.MODE_E2E: grid},
                            {types.MODE_E2E: [np.array([0.5, 1.0], dtype=np.float64)]},
                        )
                    ],
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers,
                    "release_hdemucs_cuda_cache",
                    side_effect=_fail_first_hdemucs,
                    autospec=True,
                ),
                mock.patch.object(
                    ssl_features,
                    "release_cached_ssl_models",
                    return_value=0,
                    autospec=True,
                ),
                mock.patch(
                    "stepcovnet.e2e_eval.watchdog.release_cuda_stage_cache",
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "hdemucs cleanup boom"),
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
            self.assertEqual(onset_targets, [cuda_dev, "cpu"], msg=fn_name)
            self.assertEqual(mock_arrow_handoff.call_count, 2, msg=fn_name)

            # Case 4: set_onset_model_device(onset_model, "cpu") raises with
            # offloaded_stage2=False -> finally MUST still flush Beat This!, HDemucs,
            # SSL, and CUDA stage cache rather than leaking them as a no-op.
            onset_offload_fail_events: list[str] = []

            def _onset_fail_cpu(_m, target, log=onset_offload_fail_events) -> bool:
                log.append(f"onset:{target}")
                if target == "cpu":
                    raise RuntimeError("onset offload boom")
                return True

            with (
                mock.patch.object(
                    runtime, "resolve_device", return_value=cuda_dev, autospec=True
                ),
                mock.patch.object(
                    stage_helpers,
                    "set_arrow_model_device",
                    return_value=False,
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers,
                    "set_onset_model_device",
                    side_effect=_onset_fail_cpu,
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers,
                    "resolve_phase1_for_songs",
                    return_value=[
                        (
                            song,
                            {types.MODE_E2E: grid},
                            {types.MODE_E2E: [np.array([0.5, 1.0], dtype=np.float64)]},
                        )
                    ],
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers,
                    "release_beat_this_cuda_cache",
                    side_effect=lambda log=onset_offload_fail_events: (
                        log.append("release_bt") or 0
                    ),
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers,
                    "release_hdemucs_cuda_cache",
                    side_effect=lambda log=onset_offload_fail_events: (
                        log.append("release_hd") or 0
                    ),
                    autospec=True,
                ),
                mock.patch.object(
                    ssl_features,
                    "release_cached_ssl_models",
                    side_effect=lambda *, intentional=True, log=onset_offload_fail_events: (
                        log.append("release_ssl") or 0
                    ),
                    autospec=True,
                ),
                mock.patch(
                    "stepcovnet.e2e_eval.watchdog.release_cuda_stage_cache",
                    side_effect=lambda _d, log=onset_offload_fail_events: log.append(
                        "release_cuda"
                    ),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "onset offload boom"),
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
                onset_offload_fail_events,
                [
                    f"onset:{cuda_dev}",
                    "onset:cpu",
                    "onset:cpu",
                    "release_bt",
                    "release_hd",
                    "release_ssl",
                    "release_cuda",
                ],
                msg=fn_name,
            )

            # Case 5: set_arrow_model_device(arrow_model, target_device) raises during
            # handoff -> finally flushes CUDA cache and MUST NOT restore onset_model
            # onto CUDA (prevents co-residency OOM and masking the arrow OOM error).
            arrow_restore_fail_onset_targets: list[object] = []

            def _arrow_fail_cuda(_m, target) -> bool:
                if target != "cpu":
                    raise RuntimeError("arrow reload cuda oom")
                return True

            with (
                mock.patch.object(
                    runtime, "resolve_device", return_value=cuda_dev, autospec=True
                ),
                mock.patch.object(
                    stage_helpers,
                    "set_arrow_model_device",
                    side_effect=_arrow_fail_cuda,
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers,
                    "set_onset_model_device",
                    side_effect=lambda _m, target, log=arrow_restore_fail_onset_targets: (
                        log.append(target) or True
                    ),
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers,
                    "resolve_phase1_for_songs",
                    return_value=[
                        (
                            song,
                            {types.MODE_E2E: grid},
                            {types.MODE_E2E: [np.array([0.5, 1.0], dtype=np.float64)]},
                        )
                    ],
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers, "release_beat_this_cuda_cache", autospec=True
                ),
                mock.patch.object(
                    stage_helpers, "release_hdemucs_cuda_cache", autospec=True
                ),
                mock.patch.object(
                    ssl_features,
                    "release_cached_ssl_models",
                    return_value=0,
                    autospec=True,
                ),
                mock.patch(
                    "stepcovnet.e2e_eval.watchdog.release_cuda_stage_cache",
                    autospec=True,
                ) as mock_rel_cuda_case5,
                self.assertRaisesRegex(RuntimeError, "arrow reload cuda oom"),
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
                arrow_restore_fail_onset_targets, [cuda_dev, "cpu"], msg=fn_name
            )
            self.assertEqual(mock_rel_cuda_case5.call_count, 3, msg=fn_name)

            # Case 6: Mid-handoff persistent cache-release failure with
            # offloaded_stage2=False MUST still flush remaining caches (SSL + CUDA
            # stage cache), keep onset_model off CUDA, and propagate the original error.
            case6_onset_targets: list[object] = []
            case6_cleanup_events: list[str] = []
            with (
                mock.patch.object(
                    runtime, "resolve_device", return_value=cuda_dev, autospec=True
                ),
                mock.patch.object(
                    stage_helpers,
                    "set_arrow_model_device",
                    return_value=False,
                    autospec=True,
                ) as mock_arrow_case6,
                mock.patch.object(
                    stage_helpers,
                    "set_onset_model_device",
                    side_effect=lambda _m, target, log=case6_onset_targets: (
                        log.append(target) or True
                    ),
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers,
                    "resolve_phase1_for_songs",
                    return_value=[
                        (
                            song,
                            {types.MODE_E2E: grid},
                            {types.MODE_E2E: [np.array([0.5, 1.0], dtype=np.float64)]},
                        )
                    ],
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers, "release_beat_this_cuda_cache", autospec=True
                ),
                mock.patch.object(
                    stage_helpers,
                    "release_hdemucs_cuda_cache",
                    side_effect=RuntimeError("persistent hdemucs error"),
                    autospec=True,
                ),
                mock.patch.object(
                    ssl_features,
                    "release_cached_ssl_models",
                    side_effect=lambda *, intentional=True, log=case6_cleanup_events: (
                        log.append(f"ssl:{intentional}") or 0
                    ),
                    autospec=True,
                ),
                mock.patch(
                    "stepcovnet.e2e_eval.watchdog.release_cuda_stage_cache",
                    side_effect=lambda dev, log=case6_cleanup_events: log.append(
                        f"cuda:{dev}"
                    ),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "persistent hdemucs error"),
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
            self.assertEqual(case6_onset_targets, [cuda_dev, "cpu"], msg=fn_name)
            self.assertEqual(mock_arrow_case6.call_count, 1, msg=fn_name)
            self.assertEqual(
                case6_cleanup_events, ["ssl:True", f"cuda:{cuda_dev}"], msg=fn_name
            )

            # Case 7: needs_phase1_gpu=False (oracle-only) on CUDA when onset CPU
            # offload raises -> flushing_phase1_caches=True still flushes caches.
            case7_cleanup_events: list[str] = []
            with (
                mock.patch.object(
                    runtime, "resolve_device", return_value=cuda_dev, autospec=True
                ),
                mock.patch.object(
                    stage_helpers,
                    "set_onset_model_device",
                    side_effect=RuntimeError("oracle onset offload boom"),
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers,
                    "resolve_phase1_for_songs",
                    return_value=[
                        (
                            song,
                            {types.MODE_ORACLE_ONSETS: grid},
                            {
                                types.MODE_ORACLE_ONSETS: [
                                    np.array([0.5, 1.0], dtype=np.float64)
                                ]
                            },
                        )
                    ],
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers,
                    "release_beat_this_cuda_cache",
                    side_effect=lambda log=case7_cleanup_events: log.append("bt") or 0,
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers,
                    "release_hdemucs_cuda_cache",
                    side_effect=lambda log=case7_cleanup_events: log.append("hd") or 0,
                    autospec=True,
                ),
                mock.patch.object(
                    ssl_features,
                    "release_cached_ssl_models",
                    side_effect=lambda *, intentional=True, log=case7_cleanup_events: (
                        log.append(f"ssl:{intentional}") or 0
                    ),
                    autospec=True,
                ),
                mock.patch(
                    "stepcovnet.e2e_eval.watchdog.release_cuda_stage_cache",
                    side_effect=lambda dev, log=case7_cleanup_events: log.append(
                        f"cuda:{dev}"
                    ),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "oracle onset offload boom"),
            ):
                if fn_name == "evaluate_e2e_pipeline":
                    runner.evaluate_e2e_pipeline(
                        [song],
                        onset_model=object(),
                        arrow_model=arrow_sentinel,
                        modes=(types.MODE_ORACLE_ONSETS,),
                        device="cuda",
                    )
                else:
                    runner.evaluate_e2e_decoding_sweep(
                        [song],
                        onset_model=object(),
                        arrow_model=arrow_sentinel,
                        decoding_configs=[types.E2eDecodingConfig()],
                        modes=(types.MODE_ORACLE_ONSETS,),
                        device="cuda",
                    )
            self.assertEqual(
                case7_cleanup_events,
                ["bt", "hd", "ssl:True", f"cuda:{cuda_dev}"],
                msg=fn_name,
            )

    def test_runner_validation_cuda_phase1_to_phase2_and_silence_fp_failure(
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
            sel_pair=None, sel_ens=None, song_audio=None, song_audio_map=None
        )
        # Validation errors on evaluate_e2e_pipeline & evaluate_e2e_decoding_sweep.
        with self.assertRaisesRegex(ValueError, "at least one mode"):
            runner.evaluate_e2e_pipeline([song], object(), object(), modes=())
        with self.assertRaisesRegex(ValueError, "Unsupported mode"):
            runner.evaluate_e2e_pipeline([song], object(), object(), modes=("bad",))
        with self.assertRaisesRegex(ValueError, "at least one config"):
            runner.evaluate_e2e_decoding_sweep([song], object(), object(), [])
        with self.assertRaisesRegex(ValueError, "at least one mode"):
            runner.evaluate_e2e_decoding_sweep(
                [song], object(), object(), [types.E2eDecodingConfig()], modes=()
            )
        with self.assertRaisesRegex(ValueError, "Unsupported mode"):
            runner.evaluate_e2e_decoding_sweep(
                [song], object(), object(), [types.E2eDecodingConfig()], modes=("bad",)
            )

        # Full CUDA happy path + joint_rerank_lambda > 0 + silence_fp FAIL.
        cuda_dev = torch.device("cuda", 0)
        with (
            mock.patch.object(
                runtime, "resolve_device", return_value=cuda_dev, autospec=True
            ),
            mock.patch.object(
                stage_helpers,
                "set_arrow_model_device",
                return_value=True,
                autospec=True,
            ) as mock_set_arrow,
            mock.patch.object(
                stage_helpers, "set_onset_model_device", autospec=True
            ) as mock_set_onset,
            mock.patch.object(
                stage_helpers, "release_beat_this_cuda_cache", autospec=True
            ),
            mock.patch.object(
                stage_helpers, "release_hdemucs_cuda_cache", autospec=True
            ),
            mock.patch.object(
                ssl_features, "release_cached_ssl_models", return_value=0, autospec=True
            ),
            mock.patch(
                "stepcovnet.e2e_eval.watchdog.release_cuda_stage_cache", autospec=True
            ),
            mock.patch.object(
                stage_helpers,
                "resolve_phase1_for_songs",
                return_value=[
                    (
                        song,
                        {types.MODE_E2E: grid},
                        {types.MODE_E2E: [np.array([0.5, 1.0], dtype=np.float64)]},
                    )
                ],
                autospec=True,
            ),
            mock.patch.object(
                runner.aggregation,
                "aggregate_mode_results",
                side_effect=[
                    {"guardrail_failures": ["silence_fp"], "guardrails_pass": False},
                    {"guardrail_failures": ["other"], "guardrails_pass": True},
                    {"guardrail_failures": ["other"], "guardrails_pass": True},
                    {"guardrail_failures": ["other"], "guardrails_pass": True},
                ],
                autospec=True,
            ),
            mock.patch.object(
                runner.diagnostics,
                "check_stage1_silence_fp",
                return_value={"checked": True, "silence_n_pred": 3, "passed": False},
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "preload_selection_audio_for_song",
                return_value=preloaded,
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                side_effect=lambda specs, **_kw: [
                    (
                        np.array([0.5, 1.0], dtype=np.float64),
                        np.array([1, 4], dtype=np.int64),
                    )
                    for _ in specs
                ],
                autospec=True,
            ),
            mock.patch.object(
                runner.stage1_inference,
                "resolve_stage1_beat_hmm_params",
                return_value=None,
                autospec=True,
            ),
        ):
            rep = runner.evaluate_e2e_pipeline(
                [song],
                onset_model=object(),
                arrow_model=object(),
                modes=(types.MODE_E2E,),
                decoding=types.E2eDecodingConfig(
                    joint_rerank_lambda=0.3, s1_beat_hmm_alpha=0.2
                ),
                check_silence_fp=True,
                device="cuda",
            )
            self.assertIn(
                "silence_fp", rep["modes"][types.MODE_E2E]["guardrail_failures"]
            )
            self.assertFalse(rep["modes"][types.MODE_E2E]["guardrails_pass"])
            rep2 = runner.evaluate_e2e_pipeline(
                [song],
                onset_model=object(),
                arrow_model=object(),
                modes=(types.MODE_E2E,),
                check_silence_fp=True,
                device="cuda",
            )
            self.assertIn(
                "silence_fp", rep2["modes"][types.MODE_E2E]["guardrail_failures"]
            )
            # Sweep CUDA happy path with offloaded Stage-1 restored in finally.
            reps = runner.evaluate_e2e_decoding_sweep(
                [song],
                onset_model=object(),
                arrow_model=object(),
                decoding_configs=[
                    types.E2eDecodingConfig(s1_beat_hmm_alpha=0.2),
                    types.E2eDecodingConfig(selection_hold_bias=0.3),
                ],
                modes=(types.MODE_E2E,),
                device="cuda",
            )
            self.assertEqual(len(reps), 2)
            # Offload + restore arrow for pipeline & sweep, and onset CPU + restore in finally.
            self.assertGreaterEqual(mock_set_arrow.call_count, 4)
            self.assertGreaterEqual(mock_set_onset.call_count, 4)

        # CUDA pipeline & sweep when set_arrow_model_device returns False (no release_cuda_stage_cache on offload).
        with (
            mock.patch.object(
                runtime, "resolve_device", return_value=cuda_dev, autospec=True
            ),
            mock.patch.object(
                stage_helpers,
                "set_arrow_model_device",
                return_value=False,
                autospec=True,
            ),
            mock.patch.object(stage_helpers, "set_onset_model_device", autospec=True),
            mock.patch.object(
                stage_helpers, "release_beat_this_cuda_cache", autospec=True
            ),
            mock.patch.object(
                stage_helpers, "release_hdemucs_cuda_cache", autospec=True
            ),
            mock.patch.object(
                ssl_features, "release_cached_ssl_models", return_value=0, autospec=True
            ),
            mock.patch(
                "stepcovnet.e2e_eval.watchdog.release_cuda_stage_cache", autospec=True
            ),
            mock.patch.object(
                stage_helpers,
                "resolve_phase1_for_songs",
                return_value=[
                    (
                        song,
                        {types.MODE_E2E: grid},
                        {types.MODE_E2E: [np.array([0.5, 1.0], dtype=np.float64)]},
                    )
                ],
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "preload_selection_audio_for_song",
                return_value=preloaded,
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                side_effect=lambda specs, **_kw: [
                    (
                        np.array([0.5, 1.0], dtype=np.float64),
                        np.array([1, 4], dtype=np.int64),
                    )
                    for _ in specs
                ],
                autospec=True,
            ),
        ):
            runner.evaluate_e2e_pipeline(
                [song],
                onset_model=object(),
                arrow_model=object(),
                modes=(types.MODE_E2E,),
                device="cuda",
            )
            runner.evaluate_e2e_decoding_sweep(
                [song],
                onset_model=object(),
                arrow_model=object(),
                decoding_configs=[types.E2eDecodingConfig()],
                modes=(types.MODE_E2E,),
                device="cuda",
            )

    def test_stage2a_stems48_live_handoff_pipeline_and_mixed_sweep(self) -> None:
        import dataclasses
        import pathlib
        import tempfile

        from stepcovnet.stage1 import inference as stage1_inference
        from stepcovnet.stage2 import kind_planner as kp

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            audio_p = root / "demo.ogg"
            audio_p.write_bytes(b"fake")
            np.save(
                root / "demo.muq.npy",
                np.random.default_rng(3).standard_normal((250, 16)).astype(np.float16),
            )
            # Poisoned GT-grid sidecar on disk must NEVER be read in e2e mode.
            np.save(
                root / "demo.stems48_44k.npy",
                np.full((6, 48, 36), 99.0, dtype=np.float16),
            )

            cfg_opt1 = kp.KindPlannerConfig(
                d_model=16,
                n_heads=4,
                n_layers=1,
                ffn_mult=2,
                conv_kernel=3,
                use_stems48=False,
                muq_dim=32,
            )
            ckpt_opt1 = root / "opt1.pt"
            torch.save(
                {
                    "model_state_dict": kp.BidirectionalNoteKindPlanner(
                        cfg_opt1
                    ).state_dict(),
                    "model_cfg": dataclasses.asdict(cfg_opt1),
                },
                ckpt_opt1,
            )

            cfg_opt12 = kp.KindPlannerConfig(
                d_model=16,
                n_heads=4,
                n_layers=1,
                ffn_mult=2,
                conv_kernel=3,
                use_stems48=True,
                muq_dim=32,
                stems_dim=180,
            )
            ckpt_opt12 = root / "opt12.pt"
            torch.save(
                {
                    "model_state_dict": kp.BidirectionalNoteKindPlanner(
                        cfg_opt12
                    ).state_dict(),
                    "model_cfg": dataclasses.asdict(cfg_opt12),
                },
                ckpt_opt12,
            )

            pred_grid = beat_tracking.BeatGrid(
                beat_times=np.arange(0.25, 3.25, 0.5, dtype=np.float64),
                downbeat_times=np.array([0.75, 2.75], dtype=np.float64),
                bpm=120.0,
                tracker="beat_this",
            )
            gt_times = np.array([0.75, 1.25, 1.75, 2.25], dtype=np.float64)
            chart = types.E2eChartGroundTruth(
                song_key="pack/demo",
                normalized_id="demo_hard",
                difficulty="hard",
                meter=9,
                target_density=1.0,
                n_gt_beats=6,
                gt_times_sec=gt_times,
                gt_beats=np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64),
                gt_arrow_codes=np.array([1, 2, 4, 8], dtype=np.int64),
            )
            song = types.E2eSongGroup(
                song_key="pack/demo",
                normalized_id="demo",
                audio_path=str(audio_p),
                oracle_grid=pred_grid,
                gt_bpm=120.0,
                charts=(chart,),
            )
            preloaded = generator.PreloadedSelectionAudio(
                sel_pair=None,
                sel_ens=None,
                song_audio=None,
                song_audio_map=None,
            )
            live_stems = np.full((6, 48, 36), 1.25, dtype=np.float16)
            seen_hold_priors: list[list[np.ndarray | None]] = []

            def _fake_decode(specs, **_kw):
                seen_hold_priors.append(list(_kw.get("s1_hold_start_probs", [])))
                return [
                    (
                        np.asarray(s[0], dtype=np.float64),
                        np.ones(len(s[0]), dtype=np.int64),
                    )
                    for s in specs
                ]

            cache_dir = root / "s1_cache"
            with (
                mock.patch.object(
                    stage_helpers,
                    "resolve_grid_for_mode",
                    return_value=pred_grid,
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers,
                    "resolve_song_onsets_for_mode",
                    return_value=[gt_times],
                    autospec=True,
                ),
                mock.patch.object(
                    stage1_inference,
                    "resolve_beat_synced_stems48_44k",
                    return_value=live_stems,
                    autospec=True,
                ) as stems_mock,
                mock.patch.object(
                    generator,
                    "preload_selection_audio_for_song",
                    return_value=preloaded,
                    autospec=True,
                ),
                mock.patch.object(
                    generator,
                    "decode_pack_arrows_for_onsets",
                    side_effect=_fake_decode,
                    autospec=True,
                ),
            ):
                # 1) Cold pipeline run computes live predicted-grid stems48_44k with is_oracle_grid=False.
                rep = runner.evaluate_e2e_pipeline(
                    [song],
                    onset_model=object(),
                    arrow_model=object(),
                    modes=(types.MODE_E2E,),
                    decoding=types.E2eDecodingConfig(
                        selection_kind_planner_path=str(ckpt_opt12),
                        selection_s1_hold_prior_alpha=5.0,
                        s1_hold_end_alpha=2.5,
                        selection_s1_jump_prior_alpha=3.0,
                    ),
                    cache_dir=cache_dir,
                    device="cpu",
                )
                self.assertEqual(rep["n_songs"], 1)
                self.assertEqual(stems_mock.call_count, 1)
                self.assertIs(stems_mock.call_args.kwargs["is_oracle_grid"], False)

                # 2) Mixed sweep comparing Option 1 vs Option 1+2 hits cached stems48_44k (0 extra calls)
                # and delivers distinct Stage-2A priors to each arm.
                seen_hold_priors.clear()
                reps = runner.evaluate_e2e_decoding_sweep(
                    [song],
                    onset_model=object(),
                    arrow_model=object(),
                    decoding_configs=[
                        types.E2eDecodingConfig(
                            selection_kind_planner_path=str(ckpt_opt1),
                            selection_s1_hold_prior_alpha=5.0,
                            s1_hold_end_alpha=2.5,
                            selection_s1_jump_prior_alpha=3.0,
                        ),
                        types.E2eDecodingConfig(
                            selection_kind_planner_path=str(ckpt_opt12),
                            selection_s1_hold_prior_alpha=5.0,
                            s1_hold_end_alpha=2.5,
                            selection_s1_jump_prior_alpha=3.0,
                        ),
                    ],
                    modes=(types.MODE_E2E,),
                    cache_dir=cache_dir,
                    device="cpu",
                )
                self.assertEqual(len(reps), 2)
                self.assertEqual(stems_mock.call_count, 1)
                self.assertEqual(len(seen_hold_priors), 1)
                self.assertEqual(len(seen_hold_priors[0]), 2)
                p_arm0, p_arm1 = seen_hold_priors[0]
                self.assertIsNotNone(p_arm0)
                self.assertIsNotNone(p_arm1)
                assert p_arm0 is not None and p_arm1 is not None
                self.assertFalse(np.allclose(p_arm0, p_arm1))

    def test_multi_superbatch_pure_io_prefetch_disk_cache_and_perf_warning_stdout(
        self,
    ) -> None:
        import contextlib
        import io
        import pathlib
        import tempfile
        import wave

        sr = 22050
        t_wav = np.arange(sr * 2, dtype=np.float32) / float(sr)
        pcm = (
            np.clip(0.35 * np.sin(2.0 * np.pi * 440.0 * t_wav), -1.0, 1.0) * 32767.0
        ).astype("<i2")
        grid = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 2.5, 0.5, dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        preloaded = generator.PreloadedSelectionAudio(
            sel_pair=None, sel_ens=None, song_audio=None, song_audio_map=None
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_p = pathlib.Path(tmp_dir)
            cache_dir = tmp_p / "cache"
            songs = []
            for idx in range(3):
                wav_p = tmp_p / f"song_{idx}.wav"
                with wave.open(str(wav_p), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(sr)
                    wf.writeframes(pcm.tobytes())
                chart = types.E2eChartGroundTruth(
                    song_key=f"pack/s{idx}",
                    normalized_id=f"s{idx}",
                    difficulty="challenge",
                    meter=10,
                    gt_times_sec=np.array([0.5, 1.0, 1.5], dtype=np.float64),
                    gt_arrow_codes=np.array([1, 4, 16], dtype=np.int64),
                    n_gt_beats=5,
                    target_density=1.5,
                    gt_beats=np.array([1.0, 2.0, 3.0], dtype=np.float64),
                )
                songs.append(
                    types.E2eSongGroup(
                        song_key=f"pack/s{idx}",
                        normalized_id=f"s{idx}",
                        audio_path=str(wav_p),
                        oracle_grid=grid,
                        gt_bpm=120.0,
                        charts=(chart,),
                    )
                )
            with (
                mock.patch.object(
                    generator,
                    "preload_selection_audio_for_song",
                    return_value=preloaded,
                    autospec=True,
                ),
                mock.patch.object(
                    generator,
                    "decode_pack_arrows_for_onsets",
                    side_effect=lambda specs, **_kw: [
                        (
                            np.asarray(spec[0], dtype=np.float64),
                            np.array([1, 4, 16], dtype=np.int64),
                        )
                        for spec in specs
                    ],
                    autospec=True,
                ),
            ):
                # stage2_batch_size=1 forces 3 superbatches -> exercises pure-I/O prefetch + disk cache.
                rep1 = runner.evaluate_e2e_pipeline(
                    songs,
                    onset_model=object(),
                    arrow_model=object(),
                    modes=(types.MODE_ORACLE_ONSETS,),
                    cache_dir=cache_dir,
                    stage2_batch_size=1,
                    run_name="prefetch_cold",
                )
                cached_npz = list((cache_dir / "musicality_audio").glob("*.npz"))
                self.assertEqual(len(cached_npz), 3)
                self.assertEqual(rep1["n_songs"], 3)
                self.assertEqual(rep1["n_charts"], 3)

                # Second run with progress=True hits warm disk cache & surfaces any PERF WARNING to stdout.
                buf = io.StringIO()
                with (
                    contextlib.redirect_stdout(buf),
                    mock.patch.object(
                        runner.diagnostics,
                        "build_perf_profile",
                        return_value={
                            "warnings": ["[PERF WARNING] overhead>30pct (45.0%)"],
                            "notes": [],
                            "status": "WARN",
                        },
                        autospec=True,
                    ),
                ):
                    rep2 = runner.evaluate_e2e_pipeline(
                        songs,
                        onset_model=object(),
                        arrow_model=object(),
                        modes=(types.MODE_ORACLE_ONSETS,),
                        cache_dir=cache_dir,
                        stage2_batch_size=1,
                        progress=True,
                        run_name="prefetch_warm",
                    )
                self.assertIn("[PERF WARNING] overhead>30pct (45.0%)", buf.getvalue())
                self.assertEqual(
                    rep2["modes"][types.MODE_ORACLE_ONSETS]["e2e_score"],
                    rep1["modes"][types.MODE_ORACLE_ONSETS]["e2e_score"],
                )

    def test_phase2_loop_pure_io_gate_threaded_preload_and_cancel_on_error(
        self,
    ) -> None:
        import pathlib
        import tempfile
        import types as py_types

        from stepcovnet.core import multiscale_logmel as ddc_features
        from stepcovnet.e2e_eval import watchdog as watchdog_mod
        from stepcovnet.e2e_eval.sweeps import phase2_loop
        from stepcovnet.stage2 import constants as s2_const

        grid = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 2.5, 0.5, dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        chart = types.E2eChartGroundTruth(
            song_key="pack/a",
            normalized_id="a",
            difficulty="hard",
            meter=8,
            gt_times_sec=np.array([0.5, 1.0], dtype=np.float64),
            gt_arrow_codes=np.array([1, 4], dtype=np.int64),
            n_gt_beats=5,
            target_density=1.0,
            gt_beats=np.array([1.0, 2.0], dtype=np.float64),
        )
        preloaded = generator.PreloadedSelectionAudio(
            sel_pair=None, sel_ens=None, song_audio=None, song_audio_map=None
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_p = pathlib.Path(tmp_dir)
            s0_wav = tmp_p / "a.wav"
            s1_wav = tmp_p / "b.wav"
            s0_wav.write_bytes(b"")
            s1_wav.write_bytes(b"")
            song0 = types.E2eSongGroup(
                song_key="pack/a",
                normalized_id="a",
                audio_path=str(s0_wav),
                oracle_grid=grid,
                gt_bpm=120.0,
                charts=(chart,),
            )
            song1 = types.E2eSongGroup(
                song_key="pack/b",
                normalized_id="b",
                audio_path=str(s1_wav),
                oracle_grid=grid,
                gt_bpm=120.0,
                charts=(chart,),
            )
            sb_items = [
                (
                    song0,
                    {types.MODE_ORACLE_ONSETS: grid},
                    {types.MODE_ORACLE_ONSETS: [chart.gt_times_sec]},
                ),
                (
                    song1,
                    {types.MODE_ORACLE_ONSETS: grid},
                    {types.MODE_ORACLE_ONSETS: [chart.gt_times_sec]},
                ),
            ]

            # 1) _audio_caches_ready_on_disk gating: use_mert_cache=False, CUDA non-selection,
            # missing .muq.npy / mel cache vs present caches.
            self.assertFalse(
                phase2_loop._audio_caches_ready_on_disk(
                    sb_items, object(), use_mert_cache=False
                )
            )
            self.assertFalse(
                phase2_loop._audio_caches_ready_on_disk(
                    sb_items,
                    object(),
                    use_mert_cache=True,
                    target_device=torch.device("cuda"),
                )
            )
            fake_exp_mert = py_types.SimpleNamespace(
                dataset=py_types.SimpleNamespace(
                    audio_feature_type=s2_const.AUDIO_TYPE_MERT,
                    mert_file_suffix=".muq.npy",
                    secondary_mert_file_suffix=".mert.npy",
                )
            )
            fake_exp_mel = py_types.SimpleNamespace(
                dataset=py_types.SimpleNamespace(
                    audio_feature_type=s2_const.AUDIO_TYPE_MEL,
                    mert_file_suffix="",
                    secondary_mert_file_suffix="",
                )
            )
            fake_ens = py_types.SimpleNamespace(
                members=[
                    py_types.SimpleNamespace(experiment=fake_exp_mert),
                    py_types.SimpleNamespace(experiment=fake_exp_mel),
                ]
            )
            with mock.patch.object(
                phase2_loop.arrow_models,
                "unpack_selection_arrow_ensemble",
                return_value=fake_ens,
                autospec=True,
            ):
                # Missing mel + muq/mert caches -> False
                self.assertFalse(
                    phase2_loop._audio_caches_ready_on_disk(
                        sb_items,
                        fake_ens,
                        use_mert_cache=True,
                        target_device=torch.device("cuda"),
                    )
                )
                # Add mel caches but still missing .muq.npy -> False
                for p in (s0_wav, s1_wav):
                    ddc_features.feature_cache_path(str(p)).write_bytes(b"mel")
                self.assertFalse(
                    phase2_loop._audio_caches_ready_on_disk(
                        sb_items,
                        fake_ens,
                        use_mert_cache=True,
                        target_device=torch.device("cuda"),
                    )
                )
                # Add both primary .muq.npy and secondary .mert.npy -> True
                for p in (s0_wav, s1_wav):
                    p.with_suffix(".muq.npy").write_bytes(b"muq")
                    p.with_suffix(".mert.npy").write_bytes(b"mert")
                self.assertTrue(
                    phase2_loop._audio_caches_ready_on_disk(
                        sb_items,
                        fake_ens,
                        use_mert_cache=True,
                        target_device=torch.device("cuda"),
                    )
                )
            # Single-model MERT without secondary suffix -> True when .muq.npy exists.
            fake_single = (
                object(),
                py_types.SimpleNamespace(
                    dataset=py_types.SimpleNamespace(
                        audio_feature_type=s2_const.AUDIO_TYPE_MERT,
                        mert_file_suffix=".muq.npy",
                        secondary_mert_file_suffix="",
                    )
                ),
            )
            with (
                mock.patch.object(
                    phase2_loop.arrow_models,
                    "unpack_selection_arrow_ensemble",
                    return_value=None,
                    autospec=True,
                ),
                mock.patch.object(
                    phase2_loop.arrow_models,
                    "unpack_selection_arrow_model",
                    return_value=fake_single,
                    autospec=True,
                ),
            ):
                self.assertTrue(
                    phase2_loop._audio_caches_ready_on_disk(
                        sb_items,
                        object(),
                        use_mert_cache=True,
                        target_device=torch.device("cuda"),
                    )
                )

            # 2) Multi-song threaded vs serial preload_superbatch_audio.
            seen_paths: list[str] = []

            def _fake_preload(
                path_str: str, *_a: object, **_kw: object
            ) -> generator.PreloadedSelectionAudio:
                seen_paths.append(path_str)
                return preloaded

            with mock.patch.object(
                generator,
                "preload_selection_audio_for_song",
                side_effect=_fake_preload,
                autospec=True,
            ):
                out_thr = phase2_loop.preload_superbatch_audio(
                    sb_items, object(), use_mert_cache=True, allow_threaded=True
                )
                self.assertEqual(len(out_thr), 2)
                self.assertEqual(set(seen_paths), {str(s0_wav), str(s1_wav)})
                seen_paths.clear()
                out_ser = phase2_loop.preload_superbatch_audio(
                    sb_items, object(), use_mert_cache=True, allow_threaded=False
                )
                self.assertEqual(len(out_ser), 2)
                self.assertEqual(seen_paths, [str(s0_wav), str(s1_wav)])

            # 3) Empty superbatches no-op, and BaseException during eval_fn cancels prefetch_fut.
            timings = {"audio_load_s": 0.0}
            wd = watchdog_mod.LivePerfWatchdog()
            phase2_loop.run_phase2_superbatches(
                [],
                modes=(types.MODE_ORACLE_ONSETS,),
                per_chart_repeats=1,
                arrow_model=object(),
                base_cfg=types.E2eDecodingConfig(),
                timings_targets=[timings],
                target_device=torch.device("cpu"),
                watchdog=wd,
                progress=False,
                max_sec_per_song=30.0,
                eval_fn=lambda *_a: (0.0, 0, 0, 0, 0.0),
            )
            with (
                mock.patch.object(
                    generator,
                    "preload_selection_audio_for_song",
                    return_value=preloaded,
                    autospec=True,
                ),
                self.assertRaises(KeyboardInterrupt),
            ):
                phase2_loop.run_phase2_superbatches(
                    [(64, 1, [sb_items[0]]), (64, 1, [sb_items[1]])],
                    modes=(types.MODE_ORACLE_ONSETS,),
                    per_chart_repeats=1,
                    arrow_model=object(),
                    base_cfg=types.E2eDecodingConfig(),
                    timings_targets=[timings],
                    target_device=torch.device("cpu"),
                    watchdog=wd,
                    progress=False,
                    max_sec_per_song=30.0,
                    eval_fn=lambda *_a: (_ for _ in ()).throw(
                        KeyboardInterrupt("stop")
                    ),
                )
            with (
                mock.patch.object(
                    generator,
                    "preload_selection_audio_for_song",
                    return_value=preloaded,
                    autospec=True,
                ),
                self.assertRaises(KeyboardInterrupt),
            ):
                phase2_loop.run_phase2_superbatches(
                    [(64, 1, [sb_items[0]])],
                    modes=(types.MODE_ORACLE_ONSETS,),
                    per_chart_repeats=1,
                    arrow_model=object(),
                    base_cfg=types.E2eDecodingConfig(),
                    timings_targets=[timings],
                    target_device=torch.device("cpu"),
                    watchdog=wd,
                    progress=False,
                    max_sec_per_song=30.0,
                    eval_fn=lambda *_a: (_ for _ in ()).throw(
                        KeyboardInterrupt("stop1")
                    ),
                )

            # 4) Sweep progress=True prints PERF WARNING to stdout.
            import contextlib
            import io

            buf_sw = io.StringIO()
            with (
                contextlib.redirect_stdout(buf_sw),
                mock.patch.object(
                    generator,
                    "preload_selection_audio_for_song",
                    return_value=preloaded,
                    autospec=True,
                ),
                mock.patch.object(
                    generator,
                    "decode_pack_arrows_for_onsets",
                    side_effect=lambda specs, **_kw: [
                        (
                            np.asarray(spec[0], dtype=np.float64),
                            np.array([1, 4], dtype=np.int64),
                        )
                        for spec in specs
                    ],
                    autospec=True,
                ),
                mock.patch.object(
                    runner.diagnostics,
                    "build_perf_profile",
                    return_value={
                        "warnings": ["[PERF WARNING] sweep_ovh"],
                        "notes": [],
                        "status": "WARN",
                    },
                    autospec=True,
                ),
            ):
                runner.evaluate_e2e_decoding_sweep(
                    [song0],
                    onset_model=object(),
                    arrow_model=object(),
                    decoding_configs=[types.E2eDecodingConfig()],
                    modes=(types.MODE_ORACLE_ONSETS,),
                    progress=True,
                    run_name_prefix="sw_warn",
                )
            self.assertIn("[PERF WARNING] sweep_ovh", buf_sw.getvalue())

    def test_cuda_phase1_releases_cached_kind_planners_even_when_arrow_stays_cpu(
        self,
    ) -> None:
        from stepcovnet.stage2.kind_planner import model as kp_model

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
        cuda_dev = torch.device("cuda")
        kp_model.release_cached_kind_planners()

        class _FakePlanner:
            def __init__(self) -> None:
                self.offloaded_to: list[str] = []

            def to(self, dev: str) -> _FakePlanner:
                self.offloaded_to.append(str(dev))
                return self

        try:
            with (
                mock.patch.object(
                    runtime, "resolve_device", return_value=cuda_dev, autospec=True
                ),
                mock.patch.object(
                    stage_helpers,
                    "set_arrow_model_device",
                    return_value=False,
                    autospec=True,
                ),
                mock.patch(
                    "stepcovnet.e2e_eval.watchdog.release_cuda_stage_cache",
                    autospec=True,
                ) as mock_rel_cuda,
                mock.patch.object(
                    stage_helpers, "set_onset_model_device", autospec=True
                ),
                mock.patch.object(
                    stage_helpers, "release_beat_this_cuda_cache", autospec=True
                ),
                mock.patch.object(
                    stage_helpers, "release_hdemucs_cuda_cache", autospec=True
                ),
                mock.patch.object(
                    ssl_features,
                    "release_cached_ssl_models",
                    return_value=0,
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers,
                    "resolve_phase1_for_songs",
                    return_value=[
                        (
                            song,
                            {types.MODE_E2E: grid},
                            {types.MODE_E2E: [np.array([0.5, 1.0], dtype=np.float64)]},
                        )
                    ],
                    autospec=True,
                ),
                mock.patch.object(
                    generator,
                    "preload_selection_audio_for_song",
                    return_value=preloaded,
                    autospec=True,
                ),
                mock.patch.object(
                    generator,
                    "decode_pack_arrows_for_onsets",
                    side_effect=lambda specs, **_kw: [
                        (
                            np.asarray(spec[0], dtype=np.float64),
                            np.array([1, 4], dtype=np.int64),
                        )
                        for spec in specs
                    ],
                    autospec=True,
                ),
            ):
                # 1) Populated real _PLANNER_CACHE triggers release + flush (pipeline + sweep).
                p1 = _FakePlanner()
                kp_model._PLANNER_CACHE[("p1.pt", "cuda")] = p1  # type: ignore[assignment]
                runner.evaluate_e2e_pipeline(
                    [song],
                    onset_model=object(),
                    arrow_model=object(),
                    modes=(types.MODE_E2E,),
                    device="cuda",
                    run_name="kp_rel_pipe",
                )
                self.assertEqual(p1.offloaded_to, [])
                self.assertEqual(len(kp_model._PLANNER_CACHE), 0)
                self.assertEqual(mock_rel_cuda.call_count, 2)

                p2 = _FakePlanner()
                kp_model._PLANNER_CACHE[("p2.pt", "cuda")] = p2  # type: ignore[assignment]
                runner.evaluate_e2e_decoding_sweep(
                    [song],
                    onset_model=object(),
                    arrow_model=object(),
                    decoding_configs=[types.E2eDecodingConfig()],
                    modes=(types.MODE_E2E,),
                    device="cuda",
                    run_name_prefix="kp_rel_sweep",
                )
                self.assertEqual(p2.offloaded_to, [])
                self.assertEqual(len(kp_model._PLANNER_CACHE), 0)
                self.assertEqual(mock_rel_cuda.call_count, 4)

                # 2) Orphaned Stage-2 fused CUDA runner from a previous arm triggers eviction + flush
                #    in both pipeline and sweep modes.
                from stepcovnet.stage2.evaluation import (  # noqa: PLC0415
                    static_runners,
                )

                mock_rel_cuda.reset_mock()
                orphan_key = (32, 1536, (999_999,))
                static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[orphan_key] = object()
                try:
                    runner.evaluate_e2e_pipeline(
                        [song],
                        onset_model=object(),
                        arrow_model=object(),
                        modes=(types.MODE_E2E,),
                        device="cuda",
                        run_name="orphan_fused_pipe",
                    )
                    self.assertNotIn(
                        orphan_key, static_runners.FUSED_ENSEMBLE_RUNNER_CACHE
                    )
                    self.assertEqual(mock_rel_cuda.call_count, 2)

                    static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[orphan_key] = object()
                    runner.evaluate_e2e_decoding_sweep(
                        [song],
                        onset_model=object(),
                        arrow_model=object(),
                        decoding_configs=[types.E2eDecodingConfig()],
                        modes=(types.MODE_E2E,),
                        device="cuda",
                        run_name_prefix="orphan_fused_sweep",
                    )
                    self.assertNotIn(
                        orphan_key, static_runners.FUSED_ENSEMBLE_RUNNER_CACHE
                    )
                    self.assertEqual(mock_rel_cuda.call_count, 4)
                finally:
                    static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.pop(orphan_key, None)

                # 3) Empty _PLANNER_CACHE + no fused runners + arrow already on CPU skips entry flush.
                mock_rel_cuda.reset_mock()
                runner.evaluate_e2e_pipeline(
                    [song],
                    onset_model=object(),
                    arrow_model=object(),
                    modes=(types.MODE_E2E,),
                    device="cuda",
                    run_name="kp_empty_pipe",
                )
                self.assertEqual(mock_rel_cuda.call_count, 1)
        finally:
            kp_model.release_cached_kind_planners()
