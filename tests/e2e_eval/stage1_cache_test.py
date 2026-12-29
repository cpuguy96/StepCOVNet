from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.e2e_eval import stage1_cache, types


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
        fp_quiet = stage1_cache.extend_onset_fingerprint(
            "fp1", s1_quiet_rel_db=-18.0, s1_quiet_window_sec=0.25
        )
        fp_quiet_win = stage1_cache.extend_onset_fingerprint(
            "fp1", s1_quiet_rel_db=-18.0, s1_quiet_window_sec=0.35
        )
        # Backward compatibility: default 0.0 clamp & gap4 and None quiet gate keep existing fp untouched.
        self.assertEqual(
            stage1_cache.extend_onset_fingerprint(
                "fp1",
                s1_bar_phase_tta=True,
                s1_density_clamp_band=0.0,
                s1_density_clamp_max_shift=1.2,
                s1_gap4_nms_prob_cap=0.0,
                s1_quiet_rel_db=None,
                s1_quiet_window_sec=0.5,
            ),
            fp_bar,
        )
        self.assertEqual(
            stage1_cache.extend_onset_fingerprint(
                "fp1", s1_quiet_rel_db=None, s1_quiet_window_sec=0.5
            ),
            "fp1",
        )
        self.assertEqual(
            len(
                {
                    fp_base,
                    fp_bar,
                    fp_vocab,
                    fp_hmm,
                    fp_clamp,
                    fp_clamp_max,
                    fp_gap4,
                    fp_quiet,
                    fp_quiet_win,
                }
            ),
            9,
        )

        with tempfile.TemporaryDirectory() as tmp:
            cache_base = stage1_cache.E2eStage1Cache(
                pathlib.Path(tmp), onset_fingerprint="fp1"
            )
            cache_bar = stage1_cache.E2eStage1Cache(
                pathlib.Path(tmp), onset_fingerprint="fp1", s1_bar_phase_tta=True
            )
            cache_quiet = stage1_cache.E2eStage1Cache(
                pathlib.Path(tmp), onset_fingerprint="fp1", s1_quiet_rel_db=-18.0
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
            self.assertIsNone(
                cache_quiet.load_onsets(
                    song_key="p/s",
                    difficulty="challenge",
                    meter=9,
                    target_density=1.5,
                    beat_mode="e2e",
                )
            )

    def test_beat_times_invalidates_stale_chart_caches_and_preserves_legacy(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = stage1_cache.E2eStage1Cache(
                pathlib.Path(tmp), onset_fingerprint="fp1"
            )
            legacy_digest = types.hash_cache_key(
                ["p/s", "challenge", "9", f"{1.5:.6f}", "e2e", "fp1"]
            )
            self.assertEqual(
                cache._chart_cache_path(
                    "onsets",
                    song_key="p/s",
                    difficulty="challenge",
                    meter=9,
                    target_density=1.5,
                    beat_mode="e2e",
                ),
                pathlib.Path(tmp) / "onsets" / f"{legacy_digest}.npy",
            )
            self.assertEqual(
                cache._chart_cache_path(
                    "onsets",
                    song_key="p/s",
                    difficulty="challenge",
                    meter=9,
                    target_density=1.5,
                    beat_mode="e2e",
                    beat_grid_digest="",
                    beat_times=None,
                ),
                pathlib.Path(tmp) / "onsets" / f"{legacy_digest}.npy",
            )

            beats_353 = np.linspace(0.0, 176.0, 353, dtype=np.float64)
            beats_353_copy = np.array(beats_353, dtype=np.float64, copy=True)
            beats_408 = np.linspace(0.0, 176.0, 408, dtype=np.float64)
            beats_353_shifted = beats_353 + 0.02

            onsets_353 = np.array([0.25, 0.75], dtype=np.float64)
            hp_353 = np.array([0.15, 0.85], dtype=np.float32)
            sp_353 = np.array([0.92, 0.64], dtype=np.float32)

            cache.save_onsets(
                onsets_353,
                song_key="p/s",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
                beat_times=beats_353,
            )
            cache.save_hold_probs(
                hp_353,
                song_key="p/s",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
                beat_times=beats_353,
            )
            cache.save_slot_probs(
                sp_353,
                song_key="p/s",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
                beat_times=beats_353,
            )

            hits_before = cache.cache_hits
            got_onsets = cache.load_onsets(
                song_key="p/s",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
                beat_times=beats_353_copy,
            )
            got_hp = cache.load_hold_probs(
                song_key="p/s",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
                beat_times=beats_353_copy,
            )
            got_sp = cache.load_slot_probs(
                song_key="p/s",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
                beat_times=beats_353_copy,
            )
            assert got_onsets is not None
            assert got_hp is not None
            assert got_sp is not None
            np.testing.assert_allclose(got_onsets, onsets_353)
            np.testing.assert_allclose(got_hp, hp_353, atol=1e-6)
            np.testing.assert_allclose(got_sp, sp_353, atol=1e-6)
            self.assertEqual(cache.cache_hits, hits_before + 3)

            # Changing beat_times (353 -> 408 beats, or shifted timestamps) must MISS.
            for stale_beats in (beats_408, beats_353_shifted):
                misses_before = cache.cache_misses
                self.assertIsNone(
                    cache.load_onsets(
                        song_key="p/s",
                        difficulty="challenge",
                        meter=9,
                        target_density=1.5,
                        beat_mode="e2e",
                        beat_times=stale_beats,
                    )
                )
                self.assertIsNone(
                    cache.load_hold_probs(
                        song_key="p/s",
                        difficulty="challenge",
                        meter=9,
                        target_density=1.5,
                        beat_mode="e2e",
                        beat_times=stale_beats,
                    )
                )
                self.assertIsNone(
                    cache.load_slot_probs(
                        song_key="p/s",
                        difficulty="challenge",
                        meter=9,
                        target_density=1.5,
                        beat_mode="e2e",
                        beat_times=stale_beats,
                    )
                )
                self.assertEqual(cache.cache_misses, misses_before + 3)

            # Saving 408-beat predictions keeps both 353 and 408 entries isolated.
            onsets_408 = np.array([0.20, 0.60, 1.00], dtype=np.float64)
            cache.save_onsets(
                onsets_408,
                song_key="p/s",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
                beat_times=beats_408,
            )
            got_408 = cache.load_onsets(
                song_key="p/s",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
                beat_times=beats_408,
            )
            got_353_after = cache.load_onsets(
                song_key="p/s",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
                beat_times=beats_353,
            )
            assert got_408 is not None and got_353_after is not None
            np.testing.assert_allclose(got_408, onsets_408)
            np.testing.assert_allclose(got_353_after, onsets_353)

            # hold_end_probs saves/loads independently without breaking onset/hold caches.
            he_353 = np.array([0.81, 0.42, 0.90], dtype=np.float32)
            cache.save_hold_end_probs(
                he_353,
                song_key="p/s",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
                beat_times=beats_353,
            )
            got_he = cache.load_hold_end_probs(
                song_key="p/s",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
                beat_times=beats_353,
            )
            assert got_he is not None
            np.testing.assert_allclose(got_he, he_353, atol=1e-6)
            self.assertIsNone(
                cache.load_hold_end_probs(
                    song_key="p/s",
                    difficulty="challenge",
                    meter=9,
                    target_density=1.5,
                    beat_mode="e2e",
                    beat_times=beats_408,
                )
            )

            # Explicit beat_grid_digest also isolates entries.
            self.assertIsNone(
                cache.load_onsets(
                    song_key="p/s",
                    difficulty="challenge",
                    meter=9,
                    target_density=1.5,
                    beat_mode="e2e",
                    beat_grid_digest="custom_digest_v2",
                )
            )

    def test_onset_fingerprint_isolates_threshold_and_subslot_offset_scale(
        self,
    ) -> None:
        self.assertEqual(
            stage1_cache.extend_onset_fingerprint(
                "fp1", threshold=0.5, subslot_offset_scale=0.0
            ),
            "fp1",
        )
        fp_thr = stage1_cache.extend_onset_fingerprint("fp1", threshold=0.45)
        fp_sub = stage1_cache.extend_onset_fingerprint("fp1", subslot_offset_scale=0.5)
        self.assertNotEqual(fp_thr, "fp1")
        self.assertNotEqual(fp_sub, "fp1")
        self.assertNotEqual(fp_thr, fp_sub)

        with tempfile.TemporaryDirectory() as tmp:
            c_def = stage1_cache.E2eStage1Cache(
                pathlib.Path(tmp), onset_fingerprint="fp1"
            )
            c_thr = stage1_cache.E2eStage1Cache(
                pathlib.Path(tmp), onset_fingerprint="fp1", threshold=0.45
            )
            c_sub = stage1_cache.E2eStage1Cache(
                pathlib.Path(tmp), onset_fingerprint="fp1", subslot_offset_scale=0.5
            )
            c_def.save_onsets(
                np.array([0.5], dtype=np.float64),
                song_key="p/s",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
            )
            self.assertIsNone(
                c_thr.load_onsets(
                    song_key="p/s",
                    difficulty="challenge",
                    meter=9,
                    target_density=1.5,
                    beat_mode="e2e",
                )
            )
            self.assertIsNone(
                c_sub.load_onsets(
                    song_key="p/s",
                    difficulty="challenge",
                    meter=9,
                    target_density=1.5,
                    beat_mode="e2e",
                )
            )

    def test_error_paths_disabled_cache_and_aux_methods(self) -> None:
        from unittest import mock

        disabled = stage1_cache.E2eStage1Cache(None, onset_fingerprint="fp")
        disabled.save_grid(
            beat_tracking.BeatGrid(
                beat_times=np.array([0.0, 0.5], dtype=np.float64),
                downbeat_times=np.array([0.0], dtype=np.float64),
                bpm=120.0,
                tracker="t",
            ),
            song_key="p/s",
            beat_mode="e2e",
            beat_tracker="auto",
            snap_beats=True,
        )
        disabled.save_onsets(
            np.array([0.5], dtype=np.float64),
            song_key="p/s",
            difficulty="challenge",
            meter=9,
            target_density=1.5,
            beat_mode="e2e",
        )
        disabled.save_slot_prob_grid(
            np.zeros((2, 48), dtype=np.float32),
            song_key="p/s",
            difficulty="challenge",
            meter=9,
            target_density=1.5,
            beat_mode="e2e",
        )
        self.assertIsNone(
            disabled.load_slot_prob_grid(
                song_key="p/s",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
            )
        )

        with tempfile.TemporaryDirectory() as tmp:
            cache = stage1_cache.E2eStage1Cache(
                pathlib.Path(tmp), onset_fingerprint="fp"
            )
            # Atomic save cleans up temp file when replace fails.
            with (
                mock.patch.object(
                    pathlib.Path,
                    "replace",
                    side_effect=OSError("disk full"),
                    autospec=True,
                ),
                self.assertRaisesRegex(OSError, "disk full"),
            ):
                cache.save_onsets(
                    np.array([0.5], dtype=np.float64),
                    song_key="p/s",
                    difficulty="challenge",
                    meter=9,
                    target_density=1.5,
                    beat_mode="e2e",
                )
            self.assertEqual(list(pathlib.Path(tmp).rglob("*.tmp.npy")), [])

            # Private _hold_probs_path delegates cleanly.
            self.assertIsNotNone(
                cache._hold_probs_path(
                    song_key="p/s",
                    difficulty="challenge",
                    meter=9,
                    target_density=1.5,
                    beat_mode="e2e",
                )
            )

            # Corrupt grid JSON, onset npy, float32 aux npy, and slot_prob_grid npy.
            grid_path = cache._grid_path(
                song_key="p/bad",
                beat_mode="e2e",
                beat_tracker="auto",
                snap_beats=True,
            )
            assert grid_path is not None
            grid_path.parent.mkdir(parents=True, exist_ok=True)
            grid_path.write_text("{bad json", encoding="utf-8")
            self.assertIsNone(
                cache.load_grid(
                    song_key="p/bad",
                    beat_mode="e2e",
                    beat_tracker="auto",
                    snap_beats=True,
                )
            )

            onset_path = cache._chart_cache_path(
                "onsets",
                song_key="p/bad",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
            )
            assert onset_path is not None
            onset_path.parent.mkdir(parents=True, exist_ok=True)
            onset_path.write_bytes(b"corrupt")
            self.assertIsNone(
                cache.load_onsets(
                    song_key="p/bad",
                    difficulty="challenge",
                    meter=9,
                    target_density=1.5,
                    beat_mode="e2e",
                )
            )

            hp_path = cache._hold_probs_path(
                song_key="p/bad",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
            )
            assert hp_path is not None
            hp_path.parent.mkdir(parents=True, exist_ok=True)
            hp_path.write_bytes(b"corrupt")
            self.assertIsNone(
                cache.load_hold_probs(
                    song_key="p/bad",
                    difficulty="challenge",
                    meter=9,
                    target_density=1.5,
                    beat_mode="e2e",
                )
            )

            # save/load jump_probs roundtrip.
            jp = np.array([0.1, 0.9], dtype=np.float32)
            cache.save_jump_probs(
                jp,
                song_key="p/j",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
            )
            got_jp = cache.load_jump_probs(
                song_key="p/j",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
            )
            assert got_jp is not None
            np.testing.assert_allclose(got_jp, jp, atol=1e-6)

            # Non-2D save_slot_prob_grid is ignored; corrupt & 1D loads return None.
            cache.save_slot_prob_grid(
                np.zeros((4,), dtype=np.float32),
                song_key="p/sg1d",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
            )
            self.assertIsNone(
                cache.load_slot_prob_grid(
                    song_key="p/sg1d",
                    difficulty="challenge",
                    meter=9,
                    target_density=1.5,
                    beat_mode="e2e",
                )
            )
            sg_path = cache._chart_cache_path(
                "slot_prob_grids",
                song_key="p/sg_bad",
                difficulty="challenge",
                meter=9,
                target_density=1.5,
                beat_mode="e2e",
            )
            assert sg_path is not None
            sg_path.parent.mkdir(parents=True, exist_ok=True)
            sg_path.write_bytes(b"corrupt")
            self.assertIsNone(
                cache.load_slot_prob_grid(
                    song_key="p/sg_bad",
                    difficulty="challenge",
                    meter=9,
                    target_density=1.5,
                    beat_mode="e2e",
                )
            )
            np.save(sg_path, np.zeros((4,), dtype=np.float32))
            self.assertIsNone(
                cache.load_slot_prob_grid(
                    song_key="p/sg_bad",
                    difficulty="challenge",
                    meter=9,
                    target_density=1.5,
                    beat_mode="e2e",
                )
            )

    def test_stems48_44k_cache_roundtrip_and_beat_grid_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            c1 = stage1_cache.E2eStage1Cache(
                pathlib.Path(tmp), onset_fingerprint="fp_fast"
            )
            c2 = stage1_cache.E2eStage1Cache(
                pathlib.Path(tmp), onset_fingerprint="fp_champ"
            )
            beats_pred = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
            beats_shifted = beats_pred + 0.03
            stems_arr = (
                np.arange(4 * 48 * 36, dtype=np.float32).reshape(4, 48, 36) / 1000.0
            )
            c1.save_stems48_44k(
                stems_arr,
                song_key="pack/song",
                beat_mode="e2e",
                beat_times=beats_pred,
            )
            # Shared across onset fingerprints when beat_times matches exactly.
            loaded = c2.load_stems48_44k(
                song_key="pack/song",
                beat_mode="e2e",
                beat_times=beats_pred,
            )
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.dtype, np.float16)
            self.assertEqual(loaded.shape, (4, 48, 36))
            np.testing.assert_allclose(loaded, stems_arr.astype(np.float16))
            # Isolated when beat_times or beat_mode differs.
            self.assertIsNone(
                c2.load_stems48_44k(
                    song_key="pack/song",
                    beat_mode="e2e",
                    beat_times=beats_shifted,
                )
            )
            self.assertIsNone(
                c2.load_stems48_44k(
                    song_key="pack/song",
                    beat_mode="oracle_grid",
                    beat_times=beats_pred,
                )
            )
            # Rejects mismatched beat count on save and truncated files on load.
            c1.save_stems48_44k(
                np.zeros((2, 48, 36), dtype=np.float16),
                song_key="pack/bad_len",
                beat_mode="e2e",
                beat_times=beats_pred,
            )
            self.assertIsNone(
                c1.load_stems48_44k(
                    song_key="pack/bad_len",
                    beat_mode="e2e",
                    beat_times=beats_pred,
                )
            )
            # Cover disabled cache, empty digest, invalid shape on save, corrupt/bad-shape on load.
            disabled = stage1_cache.E2eStage1Cache(None, onset_fingerprint="fp")
            self.assertIsNone(
                disabled.load_stems48_44k(song_key="pack/song", beat_mode="e2e")
            )
            disabled.save_stems48_44k(
                stems_arr,
                song_key="pack/song",
                beat_mode="e2e",
                beat_times=beats_pred,
            )
            c1.save_stems48_44k(
                np.zeros((4, 10, 36), dtype=np.float16),
                song_key="pack/bad_shape",
                beat_mode="e2e",
                beat_times=beats_pred,
            )
            self.assertIsNone(
                c1.load_stems48_44k(song_key="pack/no_digest", beat_mode="e2e")
            )
            st_p = c1._stems48_44k_path(
                song_key="pack/corrupt", beat_mode="e2e", beat_times=beats_pred
            )
            assert st_p is not None
            st_p.parent.mkdir(parents=True, exist_ok=True)
            st_p.write_bytes(b"corrupt")
            self.assertIsNone(
                c1.load_stems48_44k(
                    song_key="pack/corrupt", beat_mode="e2e", beat_times=beats_pred
                )
            )
            np.save(st_p, np.zeros((4, 10, 36), dtype=np.float16))
            self.assertIsNone(
                c1.load_stems48_44k(
                    song_key="pack/corrupt", beat_mode="e2e", beat_times=beats_pred
                )
            )

    def test_beat_tracking_code_fingerprint_invalidates_stale_grids(self) -> None:
        # Default package fingerprint is deterministic and cached across calls.
        stage1_cache._DEFAULT_BEAT_TRACKING_FP = None
        fp_first = stage1_cache.beat_tracking_code_fingerprint()
        fp_cached = stage1_cache.beat_tracking_code_fingerprint()
        self.assertEqual(len(fp_first), 16)
        self.assertEqual(fp_first, fp_cached)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pkg = root / "bt"
            reg = pkg / "regularize"
            reg.mkdir(parents=True)
            (pkg / "lattice.py").write_text("VAL = 1\n", encoding="utf-8")
            (reg / "grid.py").write_text("MODE = 'a'\n", encoding="utf-8")

            fp_v1 = stage1_cache.beat_tracking_code_fingerprint(pkg)
            fp_v1_again = stage1_cache.beat_tracking_code_fingerprint(pkg)
            self.assertEqual(fp_v1, fp_v1_again)

            cache_dir = root / "cache"
            grid = beat_tracking.BeatGrid(
                beat_times=np.array([0.0, 0.5, 1.0], dtype=np.float64),
                downbeat_times=np.array([0.0], dtype=np.float64),
                bpm=120.0,
                tracker="auto",
            )
            c_v1 = stage1_cache.E2eStage1Cache(
                cache_dir, onset_fingerprint="fp", beat_tracking_fingerprint=fp_v1
            )
            c_v1.save_grid(
                grid,
                song_key="p/s",
                beat_mode="e2e",
                beat_tracker="auto",
                snap_beats=True,
            )
            # Unchanged fingerprint -> HIT.
            c_v1_hit = stage1_cache.E2eStage1Cache(
                cache_dir, onset_fingerprint="fp", beat_tracking_fingerprint=fp_v1_again
            )
            self.assertIsNotNone(
                c_v1_hit.load_grid(
                    song_key="p/s",
                    beat_mode="e2e",
                    beat_tracker="auto",
                    snap_beats=True,
                )
            )
            self.assertEqual(c_v1_hit.cache_hits, 1)

            # Editing any file under beat_tracking/ (including regularize/) -> MISS.
            (reg / "grid.py").write_text("MODE = 'b'\n", encoding="utf-8")
            fp_v2 = stage1_cache.beat_tracking_code_fingerprint(pkg)
            self.assertNotEqual(fp_v1, fp_v2)
            c_v2 = stage1_cache.E2eStage1Cache(
                cache_dir, onset_fingerprint="fp", beat_tracking_fingerprint=fp_v2
            )
            self.assertIsNone(
                c_v2.load_grid(
                    song_key="p/s",
                    beat_mode="e2e",
                    beat_tracker="auto",
                    snap_beats=True,
                )
            )
            self.assertEqual(c_v2.cache_misses, 1)
