from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.e2e_eval import scoring


class ScoringTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in scoring.__all__))
        for sym in scoring.__all__:
            self.assertTrue(hasattr(scoring, sym), sym)

    def test_chart_scoring_and_composite_score(self) -> None:
        # Quaternary panel codes for single steps: 1, 4, 16, 64
        times = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)
        codes = np.array([1, 4, 16, 64], dtype=np.int64)
        beats = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)

        self.assertEqual(scoring.max_same_panel_streak(np.array([1, 1, 1, 4])), 3)
        self.assertAlmostEqual(
            scoring.jsd_similarity_from_counts(
                np.array([2.0, 2.0]), np.array([2.0, 2.0])
            ),
            1.0,
        )
        rec = scoring.score_generated_chart(
            times, codes, times, codes, pred_beats=beats, gt_beats=beats
        )
        self.assertAlmostEqual(rec["ev_f1_20ms"], 1.0)
        self.assertAlmostEqual(rec["matched_note_kind_acc"], 1.0)

        mono = scoring.compute_pack_monotonicity(
            {"pack/s": [(5, 1.0, 20), (10, 2.0, 40)]}
        )
        self.assertEqual(mono["pack_monotonicity_rate"], 1.0)

        score = scoring.compute_e2e_score(
            {
                **rec,
                "density_ratio": 1.0,
                "n_monotonicity_pairs": 1,
                "pack_monotonicity_rate": 1.0,
                "sm_tick_collisions": 0,
            }
        )
        self.assertGreater(score["e2e_score"], 0.9)
        self.assertTrue(score["guardrails_pass"])

    def test_gt_stats_cache_parity_and_streak_vectorized(self) -> None:
        from unittest import mock

        from stepcovnet import beat_tracking
        from stepcovnet.e2e_eval import superbatch, types

        rng = np.random.default_rng(9)
        gt_times = np.array([1.5, 0.5, 1.0, 2.0, 2.5], dtype=np.float64)
        gt_codes = np.array([16, 1, 1, 64, 5], dtype=np.int64)
        gt_beats = gt_times * 2.0
        pred_times = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)
        pred_codes = np.array([1, 4, 16, 64], dtype=np.int64)
        pred_beats = pred_times * 2.0

        rec_uncached = scoring.score_generated_chart(
            pred_times,
            pred_codes,
            gt_times,
            gt_codes,
            pred_beats=pred_beats,
            gt_beats=gt_beats,
        )
        gt_stats = scoring.precompute_gt_chart_stats(
            gt_times, gt_codes, gt_beats=gt_beats
        )
        rec_cached = scoring.score_generated_chart(
            pred_times,
            pred_codes,
            gt_times,
            gt_codes,
            pred_beats=pred_beats,
            gt_beats=gt_beats,
            gt_stats=gt_stats,
        )
        self.assertEqual(rec_uncached.keys(), rec_cached.keys())
        for k in rec_uncached:
            if isinstance(rec_uncached[k], np.ndarray):
                np.testing.assert_array_equal(rec_uncached[k], rec_cached[k])
            else:
                self.assertEqual(rec_uncached[k], rec_cached[k], k)

        # Verify gt_stats_cache_scope deduplicates GT stats across multiple calls.
        grid = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 4.0, 0.5, dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        chart = types.E2eChartGroundTruth(
            song_key="p/s",
            normalized_id="s",
            difficulty="challenge",
            meter=10,
            gt_times_sec=gt_times,
            gt_arrow_codes=gt_codes,
            n_gt_beats=8,
            target_density=1.0,
            gt_beats=gt_beats,
        )
        song = types.E2eSongGroup(
            song_key="p/s",
            normalized_id="s",
            audio_path="s.ogg",
            oracle_grid=grid,
            gt_bpm=120.0,
            charts=(chart,),
        )
        timings = {"scoring_s": 0.0, "mode_elapsed:e2e": 0.0}
        records: dict[str, list[dict[str, object]]] = {"e2e": []}
        counts: dict[str, dict[str, list[tuple[int, float, int]]]] = {
            "e2e": {"p/s": []}
        }
        with (
            mock.patch.object(
                scoring,
                "precompute_gt_chart_stats",
                wraps=scoring.precompute_gt_chart_stats,
                autospec=True,
            ) as spy_pre,
            scoring.gt_stats_cache_scope(),
        ):
            for seed_val in (1, 2, 3):
                superbatch.score_decoded_chart_batch(
                    [(song, "e2e", seed_val, chart, grid)],
                    [(pred_times, pred_codes)],
                    first_seed=1,
                    timings=timings,
                    records_by_mode=records,  # type: ignore[arg-type]
                    counts_by_mode=counts,
                )
        self.assertEqual(spy_pre.call_count, 1)

        # Verify streak helper matches reference loop on all-jump and random arrays.
        from stepcovnet.stage2 import constants as selection_constants

        self.assertEqual(scoring.max_same_panel_streak(np.array([5, 5, 5])), 0)
        rand_codes = rng.integers(0, 256, size=64, dtype=np.int64)
        digits = selection_constants.ARROW_TO_DIGITS[rand_codes]
        active = (digits == 1) | (digits == 2)
        counts_ref = np.sum(active, axis=-1)
        best_ref = cur_ref = 0
        prev_p: int | None = None
        for idx in range(rand_codes.size):
            if int(counts_ref[idx]) != 1:
                prev_p = None
                cur_ref = 0
                continue
            p_i = int(np.argmax(active[idx]))
            cur_ref = cur_ref + 1 if p_i == prev_p else 1
            prev_p = p_i
            best_ref = max(best_ref, cur_ref)
        self.assertEqual(scoring.max_same_panel_streak(rand_codes), best_ref)

    def test_gt_stats_cache_getter_and_readonly_hists(self) -> None:
        self.assertIsNone(scoring.get_active_gt_stats_cache())
        gt_times = np.array([0.0, 0.5, 1.0], dtype=np.float64)
        gt_codes = np.array([1, 4, 5], dtype=np.int64)
        gt_stats = scoring.precompute_gt_chart_stats(gt_times, gt_codes)
        self.assertFalse(gt_stats.gt_arrow_hist.flags.writeable)
        self.assertFalse(gt_stats.gt_kind_hist.flags.writeable)
        rec = scoring.score_generated_chart(
            gt_times, gt_codes, gt_times, gt_codes, gt_stats=gt_stats
        )
        self.assertFalse(rec["gt_arrow_hist"].flags.writeable)
        self.assertFalse(rec["gt_kind_hist"].flags.writeable)
        with self.assertRaises(ValueError):
            rec["gt_arrow_hist"][0] = 99.0
        with scoring.gt_stats_cache_scope() as active:
            self.assertIs(scoring.get_active_gt_stats_cache(), active)
        self.assertIsNone(scoring.get_active_gt_stats_cache())

    def test_scoring_validation_unsorted_inputs_and_equal_monotonicity(self) -> None:
        with self.assertRaises(ValueError):
            scoring.precompute_gt_chart_stats(
                np.array([0.0, 0.5]), np.array([1]), gt_beats=None
            )
        unsorted_gt = scoring.precompute_gt_chart_stats(
            np.array([1.0, 0.5]), np.array([4, 1]), gt_beats=None
        )
        np.testing.assert_allclose(unsorted_gt.gt_times_sec, [0.5, 1.0])
        nan_sep_gt = scoring.precompute_gt_chart_stats(
            np.array([2.0, float("nan"), 0.5]), np.array([64, 16, 1]), gt_beats=None
        )
        np.testing.assert_allclose(nan_sep_gt.gt_times_sec[:2], [0.5, 2.0])
        self.assertTrue(np.isnan(nan_sep_gt.gt_times_sec[2]))

        with self.assertRaises(ValueError):
            scoring.score_generated_chart(
                np.array([0.0, 0.5]),
                np.array([1]),
                np.array([0.0]),
                np.array([1]),
            )
        rec = scoring.score_generated_chart(
            np.array([1.0, 0.5]),
            np.array([4, 1]),
            np.array([0.5, 1.0]),
            np.array([1, 4]),
            pred_beats=np.array([2.0, 1.0]),
            gt_beats=np.array([1.0, 2.0]),
        )
        self.assertAlmostEqual(rec["ev_f1_20ms"], 1.0)
        rec_no_beats = scoring.score_generated_chart(
            np.array([1.0, 0.5]),
            np.array([4, 1]),
            np.array([0.5, 1.0]),
            np.array([1, 4]),
            pred_beats=None,
            gt_beats=None,
        )
        self.assertAlmostEqual(rec_no_beats["ev_f1_20ms"], 1.0)

        mono_eq = scoring.compute_pack_monotonicity(
            {"pack/s": [(10, 2.0, 40), (10, 2.0, 35)]}
        )
        self.assertEqual(mono_eq["n_pairs"], 0)
        self.assertEqual(mono_eq["pack_monotonicity_rate"], 1.0)

    def test_musicality_fields_and_audio_cache_scope_preserve_e2e_score(self) -> None:
        import pathlib
        import tempfile
        import wave
        from unittest import mock

        from stepcovnet import beat_tracking
        from stepcovnet.e2e_eval import superbatch, types
        from stepcovnet.musicality import audio as musicality_audio

        self.assertIsNone(scoring.get_active_musicality_audio_cache())
        with scoring.musicality_audio_cache_scope() as cache:
            self.assertIs(scoring.get_active_musicality_audio_cache(), cache)
            cache["k"] = None
        self.assertIsNone(scoring.get_active_musicality_audio_cache())

        # Build a real WAV with loud sustained holds and percussive jump bursts.
        sr = 22050
        dur = 12.0
        t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
        y = 0.02 * np.sin(2.0 * np.pi * 220.0 * t)
        for ts, te in ((1.0, 1.8), (3.0, 3.8), (5.0, 5.8)):
            m = (t >= ts) & (t <= te)
            y[m] += 0.55 * np.sin(2.0 * np.pi * 440.0 * t[m])
        rng = np.random.default_rng(23)
        burst = rng.standard_normal(int(0.04 * sr)).astype(np.float32) * 0.8
        for jt in (7.0, 8.0, 9.0, 10.0):
            i0 = int(round(jt * sr))
            y[i0 : i0 + len(burst)] += burst

        # Unsorted GT sequence with holds (2000->3000) and jumps (1001) + taps.
        events = [
            (0.5, 64),
            (1.0, 128),  # hold start 2000
            (1.8, 192),  # hold end 3000
            (2.2, 16),
            (2.6, 4),
            (3.0, 128),
            (3.8, 192),
            (4.2, 1),
            (4.6, 64),
            (5.0, 128),
            (5.8, 192),
            (6.2, 16),
            (6.6, 4),
            (7.0, 65),  # jump 1001
            (7.4, 1),
            (7.8, 64),
            (8.0, 65),
            (8.4, 16),
            (8.8, 4),
            (9.0, 65),
            (9.4, 1),
            (9.8, 64),
            (10.0, 65),
            (10.4, 16),
        ]
        unsorted = list(reversed(events))
        times = np.asarray([e[0] for e in unsorted], dtype=np.float64)
        codes = np.asarray([e[1] for e in unsorted], dtype=np.int64)
        beats = times * 2.0

        with tempfile.TemporaryDirectory() as tmp_dir:
            wav_path = pathlib.Path(tmp_dir) / "track.wav"
            pcm = (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2")
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())

            feats = musicality_audio.extract_audio_features_for_musicality(wav_path)
            self.assertIsNotNone(feats)
            rec_no_aud = scoring.score_generated_chart(
                times, codes, times, codes, pred_beats=beats, gt_beats=beats
            )
            rec_aud = scoring.score_generated_chart(
                times,
                codes,
                times,
                codes,
                pred_beats=beats,
                gt_beats=beats,
                audio_features=feats,
            )
            self.assertIsNotNone(rec_aud["jump_accent_lift"])
            self.assertGreater(rec_aud["jump_accent_lift"], 1.0)
            self.assertIsNotNone(rec_aud["hold_sustain_db"])
            self.assertGreater(rec_aud["hold_sustain_db"], 4.0)
            self.assertEqual(
                scoring.compute_e2e_score(rec_no_aud)["e2e_score"],
                scoring.compute_e2e_score(rec_aud)["e2e_score"],
            )

            # Precomputing gt_stats WITHOUT audio, then scoring WITH audio, must
            # recompute GT audio musicality cleanly (including aligned sorted beats).
            gt_stats_no_aud = scoring.precompute_gt_chart_stats(
                times, codes, gt_beats=beats, audio_features=None
            )
            self.assertFalse(gt_stats_no_aud.gt_musicality_has_audio)
            rec_recomp = scoring.score_generated_chart(
                times,
                codes,
                times,
                codes,
                pred_beats=beats,
                gt_beats=beats,
                gt_stats=gt_stats_no_aud,
                audio_features=feats,
            )
            self.assertAlmostEqual(
                rec_recomp["gt_jump_accent_lift"], rec_aud["gt_jump_accent_lift"]
            )
            self.assertAlmostEqual(
                rec_recomp["gt_hold_sustain_db"], rec_aud["gt_hold_sustain_db"]
            )

            # Verify superbatch deduplicates audio extraction across seeds and
            # canonicalizes non-canonical relative/dot paths to the same cache key.
            grid = beat_tracking.BeatGrid(
                beat_times=np.arange(0.0, 12.0, 0.5, dtype=np.float64),
                downbeat_times=np.array([0.0], dtype=np.float64),
                bpm=120.0,
                tracker="oracle",
            )
            chart = types.E2eChartGroundTruth(
                song_key="p/s",
                normalized_id="s",
                difficulty="challenge",
                meter=10,
                gt_times_sec=times,
                gt_arrow_codes=codes,
                n_gt_beats=24,
                target_density=2.0,
                gt_beats=beats,
            )
            song_a = types.E2eSongGroup(
                song_key="p/s",
                normalized_id="s",
                audio_path=str(wav_path),
                oracle_grid=grid,
                gt_bpm=120.0,
                charts=(chart,),
            )
            song_b = types.E2eSongGroup(
                song_key="p/s",
                normalized_id="s",
                audio_path=str(wav_path.parent / "." / wav_path.name),
                oracle_grid=grid,
                gt_bpm=120.0,
                charts=(chart,),
            )
            from typing import Any

            timings = {"scoring_s": 0.0, "mode_elapsed:e2e": 0.0}
            records: dict[str, list[dict[str, Any]]] = {"e2e": []}
            counts: dict[str, dict[str, list[tuple[int, float, int]]]] = {
                "e2e": {"p/s": []}
            }
            with (
                mock.patch.object(
                    musicality_audio,
                    "extract_audio_features_for_musicality",
                    wraps=musicality_audio.extract_audio_features_for_musicality,
                    autospec=True,
                ) as spy_aud,
                scoring.gt_stats_cache_scope(),
                scoring.musicality_audio_cache_scope(),
            ):
                superbatch.score_decoded_chart_batch(
                    [
                        (song_a, "e2e", 1, chart, grid),
                        (song_b, "e2e", 2, chart, grid),
                    ],
                    [(times, codes), (times, codes)],
                    first_seed=1,
                    timings=timings,
                    records_by_mode=records,  # type: ignore[arg-type]
                    counts_by_mode=counts,
                )
            self.assertEqual(spy_aud.call_count, 1)
            self.assertGreater(float(records["e2e"][0]["hold_sustain_db"]), 4.0)

        # Cover histogram one-sided zero, non-monotonic pack pair, and all guardrail failures.
        self.assertEqual(
            scoring.jsd_similarity_from_counts(np.zeros(4), np.ones(4)), 0.0
        )
        mono_bad = scoring.compute_pack_monotonicity(
            {"pack/s": [(5, 1.0, 50), (10, 2.0, 30)]}
        )
        self.assertEqual(mono_bad["n_pairs"], 1)
        self.assertEqual(mono_bad["n_monotonic"], 0)
        e2e_fail = scoring.compute_e2e_score(
            {
                "n_violations": 1,
                "doublestep_rate": 0.5,
                "fast_jack_rate": 0.5,
                "crossover_rate": 0.5,
                "candle_rate": 0.5,
                "arrow_dist_match": 0.1,
                "panel_entropy": 0.1,
                "max_same_panel_streak": 99,
                "n_monotonicity_pairs": 2,
                "pack_monotonicity_rate": 0.0,
                "sm_tick_collisions": 3,
            }
        )
        self.assertFalse(e2e_fail["guardrails_pass"])
        for tag in ("fast_jack", "streak", "monotonicity", "sm_collisions"):
            self.assertIn(tag, e2e_fail["guardrail_failures"])
