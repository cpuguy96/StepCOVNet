from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.e2e_eval import stage1_cache


class Stage1CacheTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in stage1_cache.__all__))
        for sym in stage1_cache.__all__:
            self.assertTrue(hasattr(stage1_cache, sym), sym)

    def test_grid_and_onset_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = stage1_cache.E2eStage1Cache(
                pathlib.Path(tmp), onset_fingerprint="fp1"
            )
            self.assertIsNone(
                cache.load_grid(
                    song_key="p/s",
                    beat_mode="e2e",
                    beat_tracker="auto",
                    snap_beats=True,
                )
            )
            self.assertEqual(cache.cache_misses, 1)

            grid = beat_tracking.BeatGrid(
                beat_times=np.array([0.0, 0.5, 1.0], dtype=np.float64),
                downbeat_times=np.array([0.0], dtype=np.float64),
                bpm=120.0,
                tracker="librosa",
            )
            cache.save_grid(
                grid,
                song_key="p/s",
                beat_mode="e2e",
                beat_tracker="auto",
                snap_beats=True,
            )
            loaded = cache.load_grid(
                song_key="p/s",
                beat_mode="e2e",
                beat_tracker="auto",
                snap_beats=True,
            )
            assert loaded is not None
            np.testing.assert_allclose(loaded.beat_times, grid.beat_times)

            onsets = np.array([0.25, 0.75], dtype=np.float64)
            cache.save_onsets(
                onsets,
                song_key="p/s",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
            )
            got = cache.load_onsets(
                song_key="p/s",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
            )
            assert got is not None
            np.testing.assert_allclose(got, onsets)
            self.assertGreaterEqual(cache.cache_hits, 2)

            hp = np.array([0.12, 0.87], dtype=np.float32)
            self.assertIsNone(
                cache.load_hold_probs(
                    song_key="p/s",
                    difficulty="challenge",
                    meter=9,
                    target_density=1.5,
                    beat_mode="e2e",
                )
            )
            cache.save_hold_probs(
                hp,
                song_key="p/s",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
            )
            got_hp = cache.load_hold_probs(
                song_key="p/s",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
            )
            assert got_hp is not None
            self.assertEqual(got_hp.dtype, np.float32)
            np.testing.assert_allclose(got_hp, hp, atol=1e-6)
            self.assertGreaterEqual(cache.cache_hits, 3)

            sp = np.array([0.95, 0.62], dtype=np.float32)
            self.assertIsNone(
                cache.load_slot_probs(
                    song_key="p/s",
                    difficulty="challenge",
                    meter=9,
                    target_density=1.5,
                    beat_mode="e2e",
                )
            )
            cache.save_slot_probs(
                sp,
                song_key="p/s",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
            )
            got_sp = cache.load_slot_probs(
                song_key="p/s",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
            )
            assert got_sp is not None
            self.assertEqual(got_sp.dtype, np.float32)
            np.testing.assert_allclose(got_sp, sp, atol=1e-6)
            # Existing hold_probs and onsets caches remain untouched.
            np.testing.assert_allclose(
                cache.load_hold_probs(
                    song_key="p/s",
                    difficulty="challenge",
                    meter=9,
                    target_density=1.5,
                    beat_mode="e2e",
                ),
                hp,
                atol=1e-6,
            )

    def test_onset_fingerprint_sensitivity_for_s1_decoding_options(self) -> None:
        self.assertEqual(stage1_cache.extend_onset_fingerprint("fp1"), "fp1")
        fp_base = stage1_cache.extend_onset_fingerprint("fp1")
        fp_bar = stage1_cache.extend_onset_fingerprint("fp1", s1_bar_phase_tta=True)
        fp_vocab = stage1_cache.extend_onset_fingerprint(
            "fp1", s1_beat_vocab_blend_weight=0.25
        )
        fp_hmm = stage1_cache.extend_onset_fingerprint("fp1", s1_beat_hmm_alpha=0.35)
        fp_clamp = stage1_cache.extend_onset_fingerprint(
            "fp1", s1_density_clamp_band=0.04
        )
        fp_clamp_max = stage1_cache.extend_onset_fingerprint(
            "fp1", s1_density_clamp_band=0.04, s1_density_clamp_max_shift=1.2
        )
        fp_gap4 = stage1_cache.extend_onset_fingerprint(
            "fp1", s1_gap4_nms_prob_cap=0.75
        )
        # Backward compatibility: default 0.0 clamp & gap4 keep existing fp untouched.
        self.assertEqual(
            stage1_cache.extend_onset_fingerprint(
                "fp1",
                s1_bar_phase_tta=True,
                s1_density_clamp_band=0.0,
                s1_density_clamp_max_shift=1.2,
                s1_gap4_nms_prob_cap=0.0,
            ),
            fp_bar,
        )
        self.assertEqual(
            len({fp_base, fp_bar, fp_vocab, fp_hmm, fp_clamp, fp_clamp_max, fp_gap4}),
            7,
        )

        with tempfile.TemporaryDirectory() as tmp:
            cache_base = stage1_cache.E2eStage1Cache(
                pathlib.Path(tmp), onset_fingerprint="fp1"
            )
            cache_bar = stage1_cache.E2eStage1Cache(
                pathlib.Path(tmp), onset_fingerprint="fp1", s1_bar_phase_tta=True
            )
            cache_base.save_onsets(
                np.array([0.5], dtype=np.float64),
                song_key="p/s",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
            )
            self.assertIsNone(
                cache_bar.load_onsets(
                    song_key="p/s",
                    difficulty="challenge",
                    meter=9,
                    target_density=1.5,
                    beat_mode="e2e",
                )
            )
