from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from stepcovnet import beat_tracking, generator
from stepcovnet.e2e_eval import superbatch, types


class SuperbatchTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in superbatch.__all__))
        for sym in superbatch.__all__:
            self.assertTrue(hasattr(superbatch, sym), sym)

    def test_evaluate_song_and_superbatch_mocked(self) -> None:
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
        timings = {"stage2_s": 0.0, "scoring_s": 0.0, "mode_elapsed:e2e": 0.0}
        records: dict[str, list[dict[str, object]]] = {"e2e": []}
        counts: dict[str, dict[str, list[tuple[int, float, int]]]] = {
            "e2e": {"pack/s": []}
        }

        decoded = [
            (np.array([0.5, 1.0], dtype=np.float64), np.array([1, 4], dtype=np.int64))
        ]
        with (
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                return_value=decoded,
                autospec=True,
            ) as mock_decode,
            superbatch.slot_probs_scope(
                {"pack/s": {"e2e": [np.array([0.92, 0.65], dtype=np.float32)]}}
            ),
        ):
            _, n_flat, max_steps, _, _ = superbatch.evaluate_song_with_decoding(
                song,
                modes=("e2e",),
                cfg=types.E2eDecodingConfig(
                    selection_rate_control_bands="cp0",
                    selection_s1_hold_prior_per_diff=True,
                    selection_s1_hold_prior_jump_guard="preserve_jump_odds",
                    selection_s1_slot_prob_gate=0.78,
                ),
                seed_list=(42,),
                grids_by_mode={"e2e": grid},
                onsets_by_mode={"e2e": [np.array([0.5, 1.0], dtype=np.float64)]},
                preloaded=preloaded,
                arrow_model=object(),
                timings=timings,
                records_by_mode=records,  # type: ignore[arg-type]
                counts_by_mode=counts,
            )
        self.assertEqual(n_flat, 1)
        self.assertEqual(max_steps, 2)
        self.assertEqual(len(records["e2e"]), 1)
        call_kw = mock_decode.call_args.kwargs
        self.assertEqual(call_kw["selection_rate_control_bands"], "cp0")
        self.assertTrue(call_kw["selection_s1_hold_prior_per_diff"])
        self.assertEqual(
            call_kw["selection_s1_hold_prior_jump_guard"], "preserve_jump_odds"
        )
        self.assertAlmostEqual(float(call_kw["selection_s1_slot_prob_gate"]), 0.78)
        self.assertIn("s1_slot_probs", call_kw)
        np.testing.assert_allclose(
            call_kw["s1_slot_probs"][0], np.array([0.92, 0.65], dtype=np.float32)
        )

    def test_score_decoded_chart_batch_guards_small_denom_and_gt_matched_jacks(
        self,
    ) -> None:
        def _run_case(
            n_steps: int, dt: float, pred_codes: np.ndarray, gt_codes: np.ndarray
        ) -> float:
            beats = np.arange(n_steps, dtype=np.float64) * 0.5
            times = beats * 0.5
            grid = beat_tracking.BeatGrid(
                beat_times=np.arange(max(4, n_steps), dtype=np.float64) * 0.5,
                downbeat_times=np.array([0.0], dtype=np.float64),
                bpm=120.0,
                tracker="oracle",
            )
            _ = dt
            chart = types.E2eChartGroundTruth(
                song_key="pack/s",
                normalized_id="s",
                difficulty="easy",
                meter=4,
                gt_times_sec=times,
                gt_arrow_codes=gt_codes,
                n_gt_beats=max(4, n_steps),
                target_density=1.0,
                gt_beats=beats,
            )
            song = types.E2eSongGroup(
                song_key="pack/s",
                normalized_id="s",
                audio_path="s.ogg",
                oracle_grid=grid,
                gt_bpm=120.0,
                charts=(chart,),
            )
            timings = {"scoring_s": 0.0, "mode_elapsed:e2e": 0.0}
            records: dict[str, list[dict[str, object]]] = {"e2e": []}
            counts: dict[str, dict[str, list[tuple[int, float, int]]]] = {
                "e2e": {"pack/s": []}
            }
            _, max_fj = superbatch.score_decoded_chart_batch(
                [(song, "e2e", 42, chart, grid)],
                [(times, pred_codes)],
                first_seed=42,
                timings=timings,
                records_by_mode=records,  # type: ignore[arg-type]
                counts_by_mode=counts,
            )
            return max_fj

        # (a) Small fast-transition denominator (6 pairs < 10) must not trigger QUALITY WARNING.
        codes_small = np.array([1] * 7, dtype=np.int64)
        self.assertEqual(_run_case(7, 0.25, codes_small, codes_small), 0.0)

        # (b) >= 10 fast transitions faithfully matching GT jacks capped <= 0.60.
        codes_jack = np.array([1] * 13, dtype=np.int64)
        self.assertLessEqual(_run_case(13, 0.25, codes_jack, codes_jack), 0.60)

        # (c) >= 10 fast transitions with unanchored collapse must propagate > 0.60.
        codes_alt = np.array(
            [1 if i % 2 == 0 else 4 for i in range(13)], dtype=np.int64
        )
        self.assertGreater(_run_case(13, 0.25, codes_jack, codes_alt), 0.60)

    def test_superbatch_forwards_s1_hold_end_probs_and_sweep_overrides(self) -> None:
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
        timings = {"stage2_s": 0.0, "scoring_s": 0.0, "mode_elapsed:e2e": 0.0}
        records: dict[str, list[dict[str, object]]] = {"e2e": []}
        counts: dict[str, dict[str, list[tuple[int, float, int]]]] = {
            "e2e": {"pack/s": []}
        }
        decoded = [
            (np.array([0.5, 1.0], dtype=np.float64), np.array([1, 4], dtype=np.int64))
        ]
        he_probs = np.array([0.82, 0.41], dtype=np.float32)
        stems_stub = np.zeros((4, 48, 36), dtype=np.float32)
        with mock.patch.object(
            generator,
            "decode_pack_arrows_for_onsets",
            return_value=decoded,
            autospec=True,
        ) as mock_decode:
            superbatch.evaluate_song_with_decoding(
                song,
                modes=("e2e",),
                cfg=types.E2eDecodingConfig(
                    s1_hold_end_alpha=1.25, s1_hold_end_center=0.70
                ),
                seed_list=(42,),
                grids_by_mode={"e2e": grid},
                onsets_by_mode={"e2e": [np.array([0.5, 1.0], dtype=np.float64)]},
                preloaded=preloaded,
                arrow_model=object(),
                timings=timings,
                records_by_mode=records,  # type: ignore[arg-type]
                counts_by_mode=counts,
                hold_end_probs_by_mode={"e2e": [he_probs]},
                stems48_44k_by_mode={"e2e": stems_stub},
            )
        call_kw = mock_decode.call_args.kwargs
        self.assertAlmostEqual(float(call_kw["s1_hold_end_alpha"]), 1.25)
        self.assertAlmostEqual(float(call_kw["s1_hold_end_center"]), 0.70)
        np.testing.assert_allclose(call_kw["s1_hold_end_probs"][0], he_probs)
        self.assertIs(call_kw["stems48_44k_list"][0], stems_stub)
        self.assertEqual(call_kw["disallow_sibling_stems48_list"], [True])

        ovr = superbatch._cand_decoding_overrides(
            types.E2eDecodingConfig(s1_hold_end_alpha=2.0, s1_hold_end_center=0.65)
        )
        self.assertAlmostEqual(float(ovr["s1_hold_end_alpha"]), 2.0)
        self.assertAlmostEqual(float(ovr["s1_hold_end_center"]), 0.65)

    def test_sm_quantization_stats_from_beats_parity_and_single_lookup(self) -> None:
        from stepcovnet.e2e_eval import diagnostics

        grid = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 4.0, 0.5, dtype=np.float64),
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        for times in (
            np.zeros((0,), dtype=np.float64),
            np.array([-0.25, 0.0, 0.25, 0.501, 1.0], dtype=np.float64),
        ):
            beats = (
                grid.times_to_beats(times)
                if times.size > 0
                else np.zeros((0,), dtype=np.float64)
            )
            self.assertEqual(
                superbatch._sm_quantization_stats_from_beats(beats, grid.bpm),
                diagnostics.compute_sm_quantization_stats(times, grid),
            )

        pred_times = np.array([0.5, 1.0, 1.5], dtype=np.float64)
        pred_codes = np.array([1, 2, 4], dtype=np.int64)
        chart = types.E2eChartGroundTruth(
            song_key="pack/s",
            normalized_id="s",
            difficulty="challenge",
            meter=10,
            gt_times_sec=pred_times,
            gt_arrow_codes=pred_codes,
            n_gt_beats=8,
            target_density=0.5,
            gt_beats=np.array([1.0, 2.0, 3.0], dtype=np.float64),
        )
        song = types.E2eSongGroup(
            song_key="pack/s",
            normalized_id="s",
            audio_path="s.ogg",
            oracle_grid=grid,
            gt_bpm=120.0,
            charts=(chart,),
        )
        timings = {"scoring_s": 0.0, "mode_elapsed:e2e": 0.0}
        records: dict[str, list[dict[str, object]]] = {"e2e": []}
        counts: dict[str, dict[str, list[tuple[int, float, int]]]] = {
            "e2e": {"pack/s": []}
        }
        orig_t2b = beat_tracking.BeatGrid.times_to_beats
        call_count = 0

        def _counting_t2b(
            self_grid: beat_tracking.BeatGrid, times: np.ndarray
        ) -> np.ndarray:
            nonlocal call_count
            call_count += 1
            return orig_t2b(self_grid, times)

        with mock.patch.object(beat_tracking.BeatGrid, "times_to_beats", _counting_t2b):
            superbatch.score_decoded_chart_batch(
                [(song, "e2e", 42, chart, grid)],
                [(pred_times, pred_codes)],
                first_seed=42,
                timings=timings,
                records_by_mode=records,  # type: ignore[arg-type]
                counts_by_mode=counts,
            )
        self.assertEqual(call_count, 1)

    def test_superbatch_and_song_empty_and_priors_and_kind_planner(self) -> None:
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
        empty_song = types.E2eSongGroup(
            song_key="pack/empty",
            normalized_id="empty",
            audio_path="e.ogg",
            oracle_grid=grid,
            gt_bpm=120.0,
            charts=(),
        )
        preloaded = generator.PreloadedSelectionAudio(
            sel_pair=None, sel_ens=None, song_audio=None, song_audio_map=None
        )
        timings = {"stage2_s": 0.0, "scoring_s": 0.0, "mode_elapsed:e2e": 0.0}
        records: dict[str, list[dict[str, object]]] = {"e2e": []}
        counts: dict[str, dict[str, list[tuple[int, float, int]]]] = {
            "e2e": {"pack/s": [], "pack/empty": []}
        }

        # Empty modes / empty charts return zero tuple.
        self.assertEqual(
            superbatch.evaluate_song_with_decoding(
                song,
                modes=(),
                cfg=types.E2eDecodingConfig(),
                seed_list=(42,),
                grids_by_mode={"e2e": grid},
                onsets_by_mode={"e2e": [np.array([0.5, 1.0])]},
                preloaded=preloaded,
                arrow_model=object(),
                timings=timings,
                records_by_mode=records,  # type: ignore[arg-type]
                counts_by_mode=counts,
            ),
            (0.0, 0, 0, 0, 0.0),
        )
        self.assertEqual(
            superbatch.evaluate_superbatch_with_decoding(
                [
                    (empty_song, {"e2e": grid}, {"e2e": []}),
                    (empty_song, {"e2e": grid}, {"e2e": []}),
                ],
                modes=("e2e",),
                cfg=types.E2eDecodingConfig(),
                seed_list=(42,),
                preloaded_per_song=[preloaded, preloaded],
                arrow_model=object(),
                max_batch_size=16,
                timings=timings,
                records_by_mode=records,  # type: ignore[arg-type]
                counts_by_mode=counts,
            ),
            (0.0, 0, 0, 0, 0.0),
        )

        hp = np.array([0.4, 0.6], dtype=np.float32)
        he = np.array([0.2, 0.8], dtype=np.float32)
        jp = np.array([0.1, 0.3], dtype=np.float32)
        s2a_hp = np.array([0.75, 0.25], dtype=np.float32)
        s2a_he = np.array([0.65, 0.35], dtype=np.float32)
        s2a_jp = np.array([0.55, 0.45], dtype=np.float32)
        s2a_post = np.full((2, 5), 0.2, dtype=np.float32)
        sp = np.array([0.9, 0.8], dtype=np.float32)
        decoded_pair = [
            (np.array([0.5, 1.0], dtype=np.float64), np.array([1, 4], dtype=np.int64)),
            (np.array([0.5, 1.0], dtype=np.float64), np.array([1, 4], dtype=np.int64)),
        ]
        song2 = types.E2eSongGroup(
            song_key="pack/s2",
            normalized_id="s2",
            audio_path="s2.ogg",
            oracle_grid=grid,
            gt_bpm=120.0,
            charts=(chart,),
        )
        counts["e2e"]["pack/s2"] = []
        from stepcovnet.stage1 import inference as stage1_inference

        with (
            mock.patch.object(
                stage1_inference,
                "load_or_extract_mert_for_audio",
                return_value=np.zeros((10, 4), dtype=np.float16),
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                return_value=decoded_pair,
                autospec=True,
            ) as mock_decode,
            mock.patch.object(
                superbatch.kind_planner,
                "predict_chart_kind_priors_and_posteriors",
                return_value=(s2a_hp, s2a_he, s2a_jp, s2a_post),
                autospec=True,
            ) as mock_kp,
            superbatch.slot_probs_scope(
                {"pack/s": {"e2e": [sp]}, "pack/s2": {"e2e": [sp]}}
            ),
        ):
            # Calibrated pooling/logodds automatically preserves Stage-1 acoustic priors.
            cfg = types.E2eDecodingConfig(
                selection_kind_planner_path="planner.pt",
                selection_kind_planner_logodds_beta=0.3,
                selection_kind_planner_pool_weight=0.4,
                selection_stream_jump_damping=0.5,
            )
            superbatch.evaluate_superbatch_with_decoding(
                [
                    (
                        song,
                        {"e2e": grid},
                        {"e2e": [np.array([0.5, 1.0], dtype=np.float64)]},
                    ),
                    (
                        song2,
                        {"e2e": grid},
                        {"e2e": [np.array([0.5, 1.0], dtype=np.float64)]},
                    ),
                ],
                modes=("e2e",),
                cfg=cfg,
                seed_list=(42,),
                preloaded_per_song=[preloaded, preloaded],
                arrow_model=object(),
                max_batch_size=16,
                timings=timings,
                records_by_mode=records,  # type: ignore[arg-type]
                counts_by_mode=counts,
                hold_probs_by_song={
                    "pack/s": {"e2e": [hp]},
                    "pack/s2": {"e2e": [hp]},
                },
                hold_end_probs_by_song={
                    "pack/s": {"e2e": [he]},
                    "pack/s2": {"e2e": [he]},
                },
                jump_probs_by_song={
                    "pack/s": {"e2e": [jp]},
                    "pack/s2": {"e2e": [jp]},
                },
            )
            self.assertEqual(mock_kp.call_count, 2)
            kw_sb = mock_decode.call_args.kwargs
            np.testing.assert_allclose(kw_sb["s1_hold_start_probs"][0], hp)
            np.testing.assert_allclose(kw_sb["s1_hold_end_probs"][0], he)
            np.testing.assert_allclose(kw_sb["s1_jump_probs"][0], jp)
            np.testing.assert_allclose(kw_sb["stage2a_posteriors"][0], s2a_post)
            self.assertIn("s1_slot_probs", kw_sb)

            mock_decode.reset_mock()
            mock_decode.return_value = decoded_pair[:1]
            mock_kp.reset_mock()
            superbatch.evaluate_song_with_decoding(
                song,
                modes=("e2e",),
                cfg=cfg,
                seed_list=(42,),
                grids_by_mode={"e2e": grid},
                onsets_by_mode={"e2e": [np.array([0.5, 1.0], dtype=np.float64)]},
                preloaded=preloaded,
                arrow_model=object(),
                timings=timings,
                records_by_mode=records,  # type: ignore[arg-type]
                counts_by_mode=counts,
                hold_probs_by_mode={"e2e": [hp]},
                hold_end_probs_by_mode={"e2e": [he]},
                jump_probs_by_mode={"e2e": [jp]},
            )
            self.assertEqual(mock_kp.call_count, 1)
            kw_song = mock_decode.call_args.kwargs
            np.testing.assert_allclose(kw_song["s1_hold_start_probs"][0], hp)
            np.testing.assert_allclose(kw_song["s1_hold_end_probs"][0], he)
            np.testing.assert_allclose(kw_song["s1_jump_probs"][0], jp)
            np.testing.assert_allclose(kw_song["stage2a_posteriors"][0], s2a_post)
            self.assertIn("s1_slot_probs", kw_song)
            self.assertIn("selection_kind_planner_logodds_beta", kw_song)
            self.assertIn("selection_kind_planner_pool_weight", kw_song)

            # Legacy mode (pool_weight=0, logodds_beta=0, keep_s1_priors=False) replaces
            # s1_hold_start/end/jump probs with Stage-2A priors on both song & superbatch.
            cfg_legacy = types.E2eDecodingConfig(
                selection_kind_planner_path="planner.pt",
            )
            mock_decode.reset_mock()
            mock_decode.return_value = decoded_pair
            superbatch.evaluate_superbatch_with_decoding(
                [
                    (
                        song,
                        {"e2e": grid},
                        {"e2e": [np.array([0.5, 1.0], dtype=np.float64)]},
                    ),
                    (
                        song2,
                        {"e2e": grid},
                        {"e2e": [np.array([0.5, 1.0], dtype=np.float64)]},
                    ),
                ],
                modes=("e2e",),
                cfg=cfg_legacy,
                seed_list=(42,),
                preloaded_per_song=[preloaded, preloaded],
                arrow_model=object(),
                max_batch_size=16,
                timings=timings,
                records_by_mode=records,  # type: ignore[arg-type]
                counts_by_mode=counts,
                hold_probs_by_song={
                    "pack/s": {"e2e": [hp]},
                    "pack/s2": {"e2e": [hp]},
                },
                hold_end_probs_by_song={
                    "pack/s": {"e2e": [he]},
                    "pack/s2": {"e2e": [he]},
                },
                jump_probs_by_song={
                    "pack/s": {"e2e": [jp]},
                    "pack/s2": {"e2e": [jp]},
                },
                stems48_44k_by_song={
                    "pack/s": {"e2e": np.zeros((4, 48, 36), dtype=np.float32)},
                },
            )
            kw_sb_legacy = mock_decode.call_args.kwargs
            np.testing.assert_allclose(kw_sb_legacy["s1_hold_start_probs"][0], s2a_hp)
            np.testing.assert_allclose(kw_sb_legacy["s1_hold_end_probs"][0], s2a_he)
            np.testing.assert_allclose(kw_sb_legacy["s1_jump_probs"][0], s2a_jp)
            np.testing.assert_allclose(kw_sb_legacy["stage2a_posteriors"][0], s2a_post)
            self.assertIsNotNone(kw_sb_legacy["stems48_44k_list"][0])
            self.assertIsNone(kw_sb_legacy["stems48_44k_list"][1])

            mock_decode.reset_mock()
            mock_decode.return_value = decoded_pair[:1]
            superbatch.evaluate_song_with_decoding(
                song,
                modes=("e2e",),
                cfg=cfg_legacy,
                seed_list=(42,),
                grids_by_mode={"e2e": grid},
                onsets_by_mode={"e2e": [np.array([0.5, 1.0], dtype=np.float64)]},
                preloaded=preloaded,
                arrow_model=object(),
                timings=timings,
                records_by_mode=records,  # type: ignore[arg-type]
                counts_by_mode=counts,
                hold_probs_by_mode={"e2e": [hp]},
                hold_end_probs_by_mode={"e2e": [he]},
                jump_probs_by_mode={"e2e": [jp]},
            )
            kw_song_legacy = mock_decode.call_args.kwargs
            np.testing.assert_allclose(kw_song_legacy["s1_hold_start_probs"][0], s2a_hp)
            np.testing.assert_allclose(kw_song_legacy["s1_hold_end_probs"][0], s2a_he)
            np.testing.assert_allclose(kw_song_legacy["s1_jump_probs"][0], s2a_jp)

            # Explicit keep_s1_priors=True preserves Stage-1 priors even when w=0, beta=0.
            cfg_keep = types.E2eDecodingConfig(
                selection_kind_planner_path="planner.pt",
                selection_kind_planner_keep_s1_priors=True,
            )
            self.assertTrue(cfg_keep.keep_s1_priors_with_kind_planner())
            self.assertFalse(cfg_legacy.keep_s1_priors_with_kind_planner())

            # Plain default config hits False branches for logodds_beta and pool_weight.
            mock_decode.reset_mock()
            mock_decode.return_value = decoded_pair[:1]
            superbatch.evaluate_superbatch_with_decoding(
                [
                    (
                        song,
                        {"e2e": grid},
                        {"e2e": [np.array([0.5, 1.0], dtype=np.float64)]},
                    ),
                ],
                modes=("e2e",),
                cfg=types.E2eDecodingConfig(),
                seed_list=(42,),
                preloaded_per_song=[preloaded],
                arrow_model=object(),
                max_batch_size=16,
                timings=timings,
                records_by_mode=records,  # type: ignore[arg-type]
                counts_by_mode=counts,
            )
            self.assertNotIn(
                "selection_kind_planner_logodds_beta", mock_decode.call_args.kwargs
            )
            self.assertNotIn(
                "selection_kind_planner_pool_weight", mock_decode.call_args.kwargs
            )
            self.assertNotIn(
                "selection_kind_planner_pool_mode", mock_decode.call_args.kwargs
            )
            self.assertNotIn(
                "selection_extreme_twist_penalty", mock_decode.call_args.kwargs
            )

    def test_phase1_pool_mode_adaptive_bands_and_twist_cli_and_superbatch_plumbing(
        self,
    ) -> None:
        from stepcovnet.e2e_eval import eval_cli, eval_cli_helpers
        from stepcovnet.e2e_eval.sweeps import superbatch_sweep

        parser = eval_cli.build_parser()
        args = parser.parse_args(
            [
                "--training_index_paths",
                "idx.json",
                "--selection_kind_planner_pool_weight",
                "0.4",
                "--selection_kind_planner_pool_mode",
                "linear",
                "--selection_rate_control_bands",
                "s2a_adaptive",
                "--selection_extreme_twist_penalty",
                "2.5",
            ]
        )
        self.assertEqual(args.selection_kind_planner_pool_mode, "linear")
        self.assertEqual(args.selection_rate_control_bands, "s2a_adaptive")
        self.assertAlmostEqual(float(args.selection_extreme_twist_penalty), 2.5)
        eval_cli_helpers.validate_cli_args(parser, args)

        with self.assertRaisesRegex(ValueError, "s2a_kind_pool_mode"):
            eval_cli_helpers.validate_decoding_knobs(
                alpha=0.0,
                center=0.5,
                nk_temp=1.0,
                slot_gate=0.0,
                slot_gate_width=0.15,
                rate_control_bands="s2a_adaptive",
                s2a_kind_pool_mode="invalid",
            )
        with self.assertRaisesRegex(ValueError, "extreme_twist_penalty"):
            eval_cli_helpers.validate_decoding_knobs(
                alpha=0.0,
                center=0.5,
                nk_temp=1.0,
                slot_gate=0.0,
                slot_gate_width=0.15,
                rate_control_bands="v4",
                extreme_twist_penalty=-1.0,
            )

        cfg = types.E2eDecodingConfig(
            selection_kind_planner_path="planner.pt",
            selection_kind_planner_pool_weight=0.4,
            selection_kind_planner_pool_mode="linear",
            selection_rate_control_bands="s2a_adaptive",
            selection_extreme_twist_penalty=2.5,
        )
        self.assertTrue(cfg.keep_s1_priors_with_kind_planner())
        ovr = superbatch_sweep.cand_decoding_overrides(cfg)
        self.assertEqual(ovr["s2a_kind_pool_mode"], "linear")
        self.assertEqual(ovr["rate_control_bands"], "s2a_adaptive")
        self.assertAlmostEqual(float(ovr["extreme_twist_penalty"]), 2.5)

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
        timings = {"stage2_s": 0.0, "scoring_s": 0.0, "mode_elapsed:e2e": 0.0}
        records: dict[str, list[dict[str, object]]] = {"e2e": []}
        counts: dict[str, dict[str, list[tuple[int, float, int]]]] = {
            "e2e": {"pack/s": []}
        }
        decoded = [
            (np.array([0.5, 1.0], dtype=np.float64), np.array([1, 4], dtype=np.int64))
        ]
        s2a_out = (
            np.array([0.2, 0.3], dtype=np.float32),
            np.array([0.1, 0.2], dtype=np.float32),
            np.array([0.05, 0.1], dtype=np.float32),
            np.zeros((2, 5), dtype=np.float32),
        )
        captured: list[dict[str, object]] = []

        def _stub_decode(*_a: object, **kw: object) -> object:
            captured.append(dict(kw))
            return decoded

        with (
            mock.patch.object(
                superbatch_sweep,
                "resolve_song_muq_for_kind_planner",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                superbatch.kind_planner,
                "predict_chart_kind_priors_and_posteriors",
                return_value=s2a_out,
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                new=_stub_decode,
            ),
        ):
            superbatch.evaluate_song_with_decoding(
                song,
                modes=("e2e",),
                cfg=cfg,
                seed_list=(42,),
                grids_by_mode={"e2e": grid},
                onsets_by_mode={"e2e": [np.array([0.5, 1.0], dtype=np.float64)]},
                preloaded=preloaded,
                arrow_model=object(),
                timings=timings,
                records_by_mode=records,  # type: ignore[arg-type]
                counts_by_mode=counts,
                hold_probs_by_mode={"e2e": [np.array([0.7, 0.8], dtype=np.float32)]},
            )
            self.assertEqual(len(captured), 1)
            kw = captured[0]
            self.assertEqual(kw["selection_kind_planner_pool_mode"], "linear")
            self.assertEqual(kw["selection_rate_control_bands"], "s2a_adaptive")
            self.assertAlmostEqual(float(kw["selection_extreme_twist_penalty"]), 2.5)  # type: ignore[arg-type]
            np.testing.assert_allclose(
                kw["s1_hold_start_probs"][0],  # type: ignore[index]
                np.array([0.7, 0.8], dtype=np.float32),
            )

        # Also cover evaluate_superbatch_with_decoding (2 songs avoids single-song fast path)
        # & evaluate_sweep_superbatch_impl forwarding non-default pool_mode and twist penalty.
        chart2 = types.E2eChartGroundTruth(
            song_key="pack/s2",
            normalized_id="s2",
            difficulty="challenge",
            meter=10,
            gt_times_sec=np.array([0.5, 1.0], dtype=np.float64),
            gt_arrow_codes=np.array([1, 4], dtype=np.int64),
            n_gt_beats=5,
            target_density=0.5,
            gt_beats=np.array([1.0, 2.0], dtype=np.float64),
        )
        song2 = types.E2eSongGroup(
            song_key="pack/s2",
            normalized_id="s2",
            audio_path="s2.ogg",
            oracle_grid=grid,
            gt_bpm=120.0,
            charts=(chart2,),
        )
        counts2: dict[str, dict[str, list[tuple[int, float, int]]]] = {
            "e2e": {"pack/s": [], "pack/s2": []}
        }
        decoded2 = [decoded[0], decoded[0]]

        def _stub_decode_pair(*_a: object, **kw: object) -> object:
            captured.append(dict(kw))
            return decoded2

        captured.clear()
        with (
            mock.patch.object(
                superbatch_sweep,
                "resolve_song_muq_for_kind_planner",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                superbatch.kind_planner,
                "predict_chart_kind_priors_and_posteriors",
                return_value=s2a_out,
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                new=_stub_decode_pair,
            ),
        ):
            superbatch.evaluate_superbatch_with_decoding(
                [
                    (
                        song,
                        {"e2e": grid},
                        {"e2e": [np.array([0.5, 1.0], dtype=np.float64)]},
                    ),
                    (
                        song2,
                        {"e2e": grid},
                        {"e2e": [np.array([0.5, 1.0], dtype=np.float64)]},
                    ),
                ],
                modes=("e2e",),
                cfg=cfg,
                seed_list=(42,),
                preloaded_per_song=[preloaded, preloaded],
                arrow_model=object(),
                max_batch_size=16,
                timings=timings,
                records_by_mode=records,  # type: ignore[arg-type]
                counts_by_mode=counts2,
            )
            self.assertEqual(len(captured), 1)
            self.assertEqual(captured[0]["selection_kind_planner_pool_mode"], "linear")
            self.assertAlmostEqual(
                float(captured[0]["selection_extreme_twist_penalty"]),  # type: ignore[arg-type]
                2.5,
            )

        captured.clear()
        with (
            mock.patch.object(
                superbatch_sweep,
                "resolve_song_muq_for_kind_planner",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                superbatch.kind_planner,
                "predict_chart_kind_priors_and_posteriors",
                return_value=s2a_out,
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                new=_stub_decode,
            ),
        ):
            superbatch.evaluate_sweep_superbatch(
                [
                    (
                        song,
                        {"e2e": grid},
                        {"e2e": [np.array([0.5, 1.0], dtype=np.float64)]},
                    ),
                ],
                modes=("e2e",),
                decoding_configs=[cfg],
                seeds_per_cand=[(42,)],
                preloaded_per_song=[preloaded],
                arrow_model=object(),
                max_batch_size=16,
                timings_list=[dict(timings)],
                records_list=[{"e2e": []}],
                counts_list=[{"e2e": {"pack/s": []}}],
            )
            self.assertEqual(len(captured), 1)
            self.assertEqual(captured[0]["selection_kind_planner_pool_mode"], "linear")
            self.assertAlmostEqual(
                float(captured[0]["selection_extreme_twist_penalty"]),  # type: ignore[arg-type]
                2.5,
            )

    def test_superbatch_batched_kind_planner_and_best_of_n_logp_weight(self) -> None:
        from stepcovnet.e2e_eval.sweeps import superbatch_sweep
        from stepcovnet.stage2.kind_planner import batch as kind_planner_batch

        grid = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 2.5, 0.5, dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        onsets = np.array([0.5, 1.0], dtype=np.float64)
        chart = types.E2eChartGroundTruth(
            song_key="pack/s1",
            normalized_id="s1",
            difficulty="challenge",
            meter=10,
            gt_times_sec=onsets,
            gt_arrow_codes=np.array([1, 4], dtype=np.int64),
            n_gt_beats=5,
            target_density=1.0,
            gt_beats=np.array([1.0, 2.0], dtype=np.float64),
        )
        song1 = types.E2eSongGroup(
            song_key="pack/s1",
            normalized_id="s1",
            audio_path="s1.ogg",
            oracle_grid=grid,
            gt_bpm=120.0,
            charts=(chart,),
        )
        song2 = types.E2eSongGroup(
            song_key="pack/s2",
            normalized_id="s2",
            audio_path="s2.ogg",
            oracle_grid=grid,
            gt_bpm=120.0,
            charts=(chart,),
        )
        preloaded = generator.PreloadedSelectionAudio(
            sel_pair=None, sel_ens=None, song_audio=None, song_audio_map=None
        )
        s2a_p = np.array([0.7, 0.3], dtype=np.float32)
        s2a_post = np.full((2, 5), 0.2, dtype=np.float32)
        s2a_out = (s2a_p, s2a_p, s2a_p, s2a_post)
        items = [
            (song1, {"e2e": grid}, {"e2e": [onsets]}),
            (song2, {"e2e": grid}, {"e2e": [onsets]}),
        ]

        # Test both replace_priors=True (legacy planner) and keep_s1_priors=True (pool_weight>0),
        # plus selection_best_of_n_logp_weight on both multi-song and single-song paths.
        for pool_w in (0.0, 0.4):
            cfg = types.E2eDecodingConfig(
                selection_kind_planner_path="fake_planner.pt",
                selection_kind_planner_pool_weight=pool_w,
                selection_best_of_n=1,
                selection_best_of_n_logp_weight=0.5,
            )
            timings = {"stage2_s": 0.0, "scoring_s": 0.0, "mode_elapsed:e2e": 0.0}
            records: dict[str, list[dict[str, object]]] = {"e2e": []}
            counts: dict[str, dict[str, list[tuple[int, float, int]]]] = {
                "e2e": {"pack/s1": [], "pack/s2": []}
            }
            with (
                mock.patch.object(
                    superbatch_sweep,
                    "resolve_song_muq_for_kind_planner",
                    return_value=None,
                    autospec=True,
                ),
                mock.patch.object(
                    kind_planner_batch,
                    "predict_charts_kind_priors_and_posteriors_batched",
                    return_value=[s2a_out, s2a_out],
                    autospec=True,
                ) as mock_batched,
                mock.patch.object(
                    generator,
                    "decode_pack_arrows_for_onsets",
                    side_effect=lambda specs, **_kw: [
                        (onsets, np.array([1, 4], dtype=np.int64)) for _ in specs
                    ],
                    autospec=True,
                ) as mock_dec,
            ):
                superbatch.evaluate_superbatch_with_decoding(
                    items,
                    modes=("e2e",),
                    cfg=cfg,
                    seed_list=(42,),
                    preloaded_per_song=[preloaded, preloaded],
                    arrow_model=object(),
                    max_batch_size=16,
                    timings=timings,
                    records_by_mode=records,  # type: ignore[arg-type]
                    counts_by_mode=counts,
                )
                mock_batched.assert_called_once()
                if pool_w == 0.0:
                    self.assertIn("s1_hold_start_probs", mock_dec.call_args.kwargs)
                else:
                    self.assertNotIn("s1_hold_start_probs", mock_dec.call_args.kwargs)

        # Single-song path with selection_best_of_n_logp_weight != None.
        cfg_single = types.E2eDecodingConfig(
            selection_best_of_n=1,
            selection_best_of_n_logp_weight=0.5,
        )
        with mock.patch.object(
            generator,
            "decode_pack_arrows_for_onsets",
            return_value=[(onsets, np.array([1, 4], dtype=np.int64))],
            autospec=True,
        ):
            superbatch.evaluate_song_with_decoding(
                song1,
                modes=("e2e",),
                cfg=cfg_single,
                seed_list=(42,),
                grids_by_mode={"e2e": grid},
                onsets_by_mode={"e2e": [onsets]},
                preloaded=preloaded,
                arrow_model=object(),
                timings={"stage2_s": 0.0, "scoring_s": 0.0, "mode_elapsed:e2e": 0.0},
                records_by_mode={"e2e": []},  # type: ignore[arg-type]
                counts_by_mode={"e2e": {"pack/s1": []}},
            )

    def test_best_of_n_learned_verifier_preloaded_once_and_cli_wired(self) -> None:
        import pathlib
        import tempfile

        from stepcovnet.e2e_eval import cli as e2e_cli
        from stepcovnet.e2e_eval import eval_cli, multi_suite
        from stepcovnet.generator import best_of_n_rerank as musicality_rerank
        from stepcovnet.musicality import bt_verifier

        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        onsets = np.array([0.0, 0.5], dtype=np.float64)
        chart = types.E2eChartGroundTruth(
            song_key="pack/s1",
            normalized_id="s1",
            difficulty="challenge",
            meter=10,
            gt_times_sec=onsets,
            gt_arrow_codes=np.array([1, 4], dtype=np.int64),
            n_gt_beats=3,
            target_density=1.0,
            gt_beats=np.array([0.0, 1.0], dtype=np.float64),
        )
        song1 = types.E2eSongGroup(
            song_key="pack/s1",
            normalized_id="s1",
            audio_path="s1.ogg",
            oracle_grid=grid,
            gt_bpm=120.0,
            charts=(chart,),
        )
        song2 = types.E2eSongGroup(
            song_key="pack/s2",
            normalized_id="s2",
            audio_path="s2.ogg",
            oracle_grid=grid,
            gt_bpm=120.0,
            charts=(chart,),
        )
        preloaded = generator.PreloadedSelectionAudio(
            sel_pair=None, sel_ens=None, song_audio=None, song_audio_map=None
        )
        ens = bt_verifier.BTVerifierEnsemble(n_members=2, hidden_dim=8, dropout=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = pathlib.Path(tmp) / "bt_e2e.pt"
            bt_verifier.save_bt_verifier(ens, ckpt)
            bt_verifier.clear_bt_verifier_cache()

            parser = eval_cli.build_parser()
            args = parser.parse_args(
                [
                    "--training_index_paths",
                    "dummy.json",
                    "--selection_best_of_n",
                    "2",
                    "--selection_learned_verifier_path",
                    str(ckpt),
                    "--selection_learned_verifier_mode",
                    "wco",
                    "--selection_learned_verifier_blend",
                    "0.5",
                ]
            )
            eval_cli.validate_cli_args(parser, args)
            cfg = e2e_cli._build_decoding_from_args(args)
            self.assertEqual(cfg.selection_learned_verifier_path, str(ckpt))
            self.assertEqual(cfg.selection_learned_verifier_mode, "wco")
            self.assertEqual(cfg.selection_learned_verifier_blend, 0.5)
            suite = multi_suite.SuiteSpec(
                name="id", training_index_paths=("dummy.json",)
            )
            sig1 = multi_suite.compute_suite_run_signature(
                suite=suite,
                split="val",
                modes=("e2e",),
                seeds=(42,),
                check_silence_fp=False,
                max_songs=0,
                difficulties=None,
                exclude_normalized_ids=(),
                exclude_bundles=(),
                exclude_difficulties=(),
                onset_paths=["s1.pt"],
                onset_weights=None,
                onset_hold_weights=None,
                onset_jump_weights=None,
                onset_intro_weights=None,
                onset_combiner_path=None,
                arrow_paths=["s2.pt"],
                arrow_weights=None,
                arrow_blend_mode="probs",
                arrow_meta_stacker_path=None,
                selection_weight_int8=False,
                decoding=cfg,
                sweep_cfgs=[cfg],
                run_name="bt",
            )
            self.assertEqual(len(sig1), 32)
            cfg_no_lv = types.E2eDecodingConfig(selection_best_of_n=2)
            sig2 = multi_suite.compute_suite_run_signature(
                suite=suite,
                split="val",
                modes=("e2e",),
                seeds=(42,),
                check_silence_fp=False,
                max_songs=0,
                difficulties=None,
                exclude_normalized_ids=(),
                exclude_bundles=(),
                exclude_difficulties=(),
                onset_paths=["s1.pt"],
                onset_weights=None,
                onset_hold_weights=None,
                onset_jump_weights=None,
                onset_intro_weights=None,
                onset_combiner_path=None,
                arrow_paths=["s2.pt"],
                arrow_weights=None,
                arrow_blend_mode="probs",
                arrow_meta_stacker_path=None,
                selection_weight_int8=False,
                decoding=cfg_no_lv,
                sweep_cfgs=None,
                run_name="bt",
            )
            self.assertNotEqual(sig1, sig2)

            items = [
                (song1, {"e2e": grid}, {"e2e": [onsets]}),
                (song2, {"e2e": grid}, {"e2e": [onsets]}),
            ]
            with (
                mock.patch.object(
                    bt_verifier,
                    "load_bt_verifier",
                    wraps=bt_verifier.load_bt_verifier,
                    autospec=True,
                ) as spy_load,
                mock.patch.object(
                    musicality_rerank,
                    "decode_pack_with_best_of_n",
                    side_effect=lambda specs, **_kw: [
                        (onsets, np.array([1, 4], dtype=np.int64)) for _ in specs
                    ],
                    autospec=True,
                ) as spy_rerank,
            ):
                superbatch.evaluate_superbatch_with_decoding(
                    items,
                    modes=("e2e",),
                    cfg=cfg,
                    seed_list=(42,),
                    preloaded_per_song=[preloaded, preloaded],
                    arrow_model=object(),
                    max_batch_size=16,
                    timings={
                        "stage2_s": 0.0,
                        "scoring_s": 0.0,
                        "mode_elapsed:e2e": 0.0,
                    },
                    records_by_mode={"e2e": []},  # type: ignore[arg-type]
                    counts_by_mode={"e2e": {"pack/s1": [], "pack/s2": []}},
                )
                superbatch.evaluate_song_with_decoding(
                    song1,
                    modes=("e2e",),
                    cfg=cfg,
                    seed_list=(42,),
                    grids_by_mode={"e2e": grid},
                    onsets_by_mode={"e2e": [onsets]},
                    preloaded=preloaded,
                    arrow_model=object(),
                    timings={
                        "stage2_s": 0.0,
                        "scoring_s": 0.0,
                        "mode_elapsed:e2e": 0.0,
                    },
                    records_by_mode={"e2e": []},  # type: ignore[arg-type]
                    counts_by_mode={"e2e": {"pack/s1": []}},
                )
                self.assertEqual(spy_load.call_count, 1)
                self.assertEqual(spy_rerank.call_count, 2)
                for call in spy_rerank.call_args_list:
                    self.assertIsNotNone(call.kwargs["learned_verifier"])
                    v_cfg = call.kwargs["verifier_config"]
                    self.assertEqual(v_cfg.learned_verifier_mode, "wco")
                    self.assertEqual(v_cfg.learned_verifier_blend, 0.5)

                # Greedy mode and blend=0.0 skip loading BT verifier even when path is set.
                bt_verifier.clear_bt_verifier_cache()
                for skip_cfg in (
                    types.E2eDecodingConfig(
                        selection_best_of_n=2,
                        selection_greedy=True,
                        selection_learned_verifier_path=str(ckpt),
                    ),
                    types.E2eDecodingConfig(
                        selection_best_of_n=2,
                        selection_learned_verifier_path=str(ckpt),
                        selection_learned_verifier_blend=0.0,
                    ),
                ):
                    _, active_bt = superbatch._resolve_best_of_n_verifier(skip_cfg)
                    self.assertIsNone(active_bt)
                self.assertEqual(spy_load.call_count, 1)
            bt_verifier.clear_bt_verifier_cache()

    def test_superbatch_forwards_stems48_and_chroma_to_joint_rerank(self) -> None:
        from stepcovnet.e2e_eval import joint_rerank_scorer

        grid = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 2.5, 0.5, dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        onsets = np.array([0.5, 1.0], dtype=np.float64)

        def _make_song(key: str) -> types.E2eSongGroup:
            ch = types.E2eChartGroundTruth(
                song_key=key,
                normalized_id=key.split("/")[-1],
                difficulty="challenge",
                meter=10,
                gt_times_sec=onsets,
                gt_arrow_codes=np.array([1, 4], dtype=np.int64),
                n_gt_beats=5,
                target_density=0.5,
                gt_beats=np.array([1.0, 2.0], dtype=np.float64),
            )
            return types.E2eSongGroup(
                song_key=key,
                normalized_id=key.split("/")[-1],
                audio_path="/nonexistent/unseen.mp3",
                oracle_grid=grid,
                gt_bpm=120.0,
                charts=(ch,),
            )

        song1, song2 = _make_song("pack/s1"), _make_song("pack/s2")
        stems_arr = np.ones((5, 48, 36), dtype=np.float16)
        chroma_arr = np.ones((12, 100), dtype=np.float32)
        preloaded = generator.PreloadedSelectionAudio(
            sel_pair=None,
            sel_ens=None,
            song_audio=None,
            song_audio_map=None,
            chroma=chroma_arr,
        )
        stems_map = {
            "pack/s1": {"e2e": stems_arr, "oracle_grid": stems_arr},
            "pack/s2": {"e2e": stems_arr, "oracle_grid": stems_arr},
        }
        items = [
            (
                song1,
                {"e2e": grid, "oracle_grid": grid},
                {"e2e": [onsets], "oracle_grid": [onsets]},
            ),
            (
                song2,
                {"e2e": grid, "oracle_grid": grid},
                {"e2e": [onsets], "oracle_grid": [onsets]},
            ),
        ]
        with (
            mock.patch.object(
                joint_rerank_scorer,
                "maybe_rerank_and_align_chart",
                wraps=joint_rerank_scorer.maybe_rerank_and_align_chart,
                autospec=True,
            ) as spy_rr,
            mock.patch.object(
                generator,
                "decode_pack_arrows_for_onsets",
                side_effect=lambda specs, **_kw: [
                    (onsets, np.array([1, 4], dtype=np.int64)) for _ in specs
                ],
                autospec=True,
            ),
        ):
            superbatch.evaluate_superbatch_with_decoding(
                items,
                modes=("e2e", "oracle_grid"),
                cfg=types.E2eDecodingConfig(),
                seed_list=(42,),
                preloaded_per_song=[preloaded, preloaded],
                arrow_model=object(),
                max_batch_size=16,
                timings={
                    "stage2_s": 0.0,
                    "scoring_s": 0.0,
                    "mode_elapsed:e2e": 0.0,
                    "mode_elapsed:oracle_grid": 0.0,
                },
                records_by_mode={"e2e": [], "oracle_grid": []},  # type: ignore[arg-type]
                counts_by_mode={
                    "e2e": {"pack/s1": [], "pack/s2": []},
                    "oracle_grid": {"pack/s1": [], "pack/s2": []},
                },
                stems48_44k_by_song=stems_map,
            )
            superbatch.evaluate_song_with_decoding(
                song1,
                modes=("e2e", "oracle_grid"),
                cfg=types.E2eDecodingConfig(),
                seed_list=(42,),
                grids_by_mode={"e2e": grid, "oracle_grid": grid},
                onsets_by_mode={"e2e": [onsets], "oracle_grid": [onsets]},
                preloaded=preloaded,
                arrow_model=object(),
                timings={
                    "stage2_s": 0.0,
                    "scoring_s": 0.0,
                    "mode_elapsed:e2e": 0.0,
                    "mode_elapsed:oracle_grid": 0.0,
                },
                records_by_mode={"e2e": [], "oracle_grid": []},  # type: ignore[arg-type]
                counts_by_mode={
                    "e2e": {"pack/s1": []},
                    "oracle_grid": {"pack/s1": []},
                },
                stems48_44k_by_mode=stems_map["pack/s1"],
            )
        self.assertEqual(spy_rr.call_count, 6)
        for call in spy_rr.call_args_list:
            kw = call.kwargs
            self.assertIs(kw["stems48_44k"], stems_arr)
            self.assertIs(kw["chroma"], chroma_arr)
            self.assertEqual(
                kw["disallow_sibling_stems48"], kw["mode"] != "oracle_grid"
            )
