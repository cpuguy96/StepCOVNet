from __future__ import annotations

import contextlib
import dataclasses
import io
import os
import pathlib
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from stepcovnet.stage2 import config, hold_state, motif, motif_audio
from stepcovnet.stage2.datasets import audio, aux_disk_cache, aux_features, loader
from tests.stage2._fixtures import (
    _SMALL_MERT_DIM,
    _arrow_code,
    _write_synthetic_selection_dataset,
)


class SelectionDatasetsAuxFeaturesTest(unittest.TestCase):
    def test_motif_v3_rhythm_context_exact_causality_k4_and_step_parity(self) -> None:
        """Verify Wave-4 [55..58] values, strict causality, K4 invariance, and cache."""
        rows = [
            "0100",
            "0010",
            "0100",
            "1000",
            "0100",
            "0010",
            "0100",
            "0001",
        ]
        codes = np.array([_arrow_code(r) for r in rows], dtype=np.int64)
        beats = np.array([0.0, 0.5, 1.0, 7.9, 1.5, 2.0, 2.5, 4.0], dtype=np.float64)
        n = len(codes)
        top_k = 2
        cand_idx = np.full((n, top_k), -1, dtype=np.int64)
        cand_sim = np.zeros((n, top_k), dtype=np.float32)
        cand_lag = np.zeros((n, top_k), dtype=np.float32)
        cand_idx[7, 0] = 3
        cand_sim[7, 0] = 0.9
        cand_lag[7, 0] = 3.9
        cand_idx[7, 1] = 4
        cand_sim[7, 1] = 0.5
        cand_lag[7, 1] = 2.5
        motif_idx = motif.CausalMotifIndex(
            match_idx=cand_idx[:, 0],
            match_sim=cand_sim[:, 0],
            match_beat_lag=cand_lag[:, 0],
            cand_idx=cand_idx,
            cand_sim=cand_sim,
            cand_beat_lag=cand_lag,
        )

        cf_seq, ct_seq, cv_seq = motif.compute_motif_v3_candidates_sequence(
            codes,
            motif_idx,
            min_sim=0.0,
            include_prev_cont=True,
            include_rhythm_context=True,
            beats=beats,
        )
        self.assertEqual(cf_seq.shape, (n, top_k + 2, 59))
        np.testing.assert_allclose(cf_seq[7, 0, 55:59], [1.0, 1.0, 1.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(cf_seq[7, 1, 55:59], [0.0, 0.0, 0.0, 0.0], atol=1e-6)

        for t in range(n):
            cf_s, ct_s, cv_s = motif.motif_v3_candidates_for_step(
                t,
                codes[:t],
                motif_idx,
                min_sim=0.0,
                include_prev_cont=True,
                include_rhythm_context=True,
                beats=beats,
            )
            np.testing.assert_allclose(cf_s, cf_seq[t], atol=1e-6)
            np.testing.assert_array_equal(ct_s, ct_seq[t])
            np.testing.assert_array_equal(cv_s, cv_seq[t])

        codes_fut = codes.copy()
        codes_fut[6:] = _arrow_code("1111")
        cf_fut, _, _ = motif.compute_motif_v3_candidates_sequence(
            codes_fut,
            motif_idx,
            min_sim=0.0,
            include_prev_cont=True,
            include_rhythm_context=True,
            beats=beats,
        )
        np.testing.assert_allclose(cf_seq[:7], cf_fut[:7], atol=1e-6)

        for mode in range(4):
            m_codes = hold_state.mirror_arrow_codes(codes, mode)
            cf_m, _, _ = motif.compute_motif_v3_candidates_sequence(
                m_codes,
                motif_idx,
                min_sim=0.0,
                include_prev_cont=True,
                include_rhythm_context=True,
                beats=beats,
            )
            np.testing.assert_allclose(
                cf_m[:, :, 55:59], cf_seq[:, :, 55:59], atol=1e-6
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(root, with_mel=False)
            ds_off = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="none",
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                use_motif_v3_rhythm_context=False,
            )
            ds_on = dataclasses.replace(ds_off, use_motif_v3_rhythm_context=True)
            ch = loader.load_selection_split(ds_off, split="val")[0]
            cf_55, _, _ = ch.get_motif_v3_candidates(ds_off, mirror_mode=0)
            cf_59, _, _ = ch.get_motif_v3_candidates(ds_on, mirror_mode=0)
            self.assertEqual(cf_55.shape[-1], 55)
            self.assertEqual(cf_59.shape[-1], 59)
            np.testing.assert_allclose(cf_59[:, :, :55], cf_55, atol=1e-6)

    def test_build_aux_features_cache_variants_and_prewarm_caps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_mert = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
                mirror_augment=True,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
                use_mert_accent_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_future_rhythm_lookahead=True,
            )
            charts = loader.load_selection_split(ds_mert, split="train")
            charts.extend(loader.load_selection_split(ds_mert, split="val"))
            ch = dataclasses.replace(charts[0], panel_recency=None, foot_stance=None)

            # Empty list is a clean no-op.
            aux_features.precompute_selection_aux([], ds_mert)

            # Clean build caches per (config_key, mirror_mode); corruption bypasses cache.
            self.assertNotEqual(
                aux_features._aux_cache_key(ds_mert, 0),
                aux_features._aux_cache_key(ds_mert, 1),
            )
            a0 = aux_features.build_aux_features(ch, ds_mert, mirror_mode=0)
            self.assertIs(
                aux_features.build_aux_features(ch, ds_mert, mirror_mode=0), a0
            )
            self.assertEqual(a0.shape, (ch.n_steps, ds_mert.aux_dim))

            a_corr = aux_features.build_aux_features(
                ch, ds_mert, mirror_mode=0, audio_corruption="zeros"
            )
            self.assertEqual(a_corr.shape, a0.shape)
            self.assertEqual(len(ch._aux_cache), 1)

            ds_min = dataclasses.replace(
                ds_mert,
                use_beat_phase=False,
                use_hold_state_input=False,
                use_panel_recency_input=False,
                use_difficulty_input=False,
                use_density_input=False,
                use_mert_accent_input=False,
                use_motif_input=False,
                use_foot_stance_input=False,
                use_sustain_to_next_input=False,
                use_future_rhythm_lookahead=False,
            )
            self.assertEqual(
                aux_features.build_aux_features(ch, ds_min).shape,
                (ch.n_steps, ds_min.aux_dim),
            )

            # Zero caps leave aux and v3 caches empty, while worker pool warms audio caches.
            for c in charts:
                c._aux_cache.clear()
                c._motif_v3_cand_cache.clear()
            aux_features.precompute_selection_aux(
                charts,
                ds_mert,
                max_aux_cache_bytes=0,
                max_v3_cache_bytes=0,
                include_ddcl_mert_pooled=True,
                num_workers=2,
            )
            self.assertTrue(all(len(c._aux_cache) == 0 for c in charts))
            self.assertTrue(all(len(c._motif_v3_cand_cache) == 0 for c in charts))
            self.assertTrue(all(c._ddcl_mert_pooled_cache is not None for c in charts))
            # Once pooled per-step MERT is populated, raw song-level audio cache
            # should be cleared to reclaim multi-GB dead host RAM on TPU/L4 runs.
            raw_cache = getattr(charts[0]._song_audio_loader, "_song_audio_cache", None)
            self.assertIsNotNone(raw_cache)
            assert raw_cache is not None
            self.assertEqual(raw_cache.cached_song_count, 0)

            # Single-mode cap warms mode=0 only for aux and v3.
            ch0 = charts[0]
            aux_one_mode_bytes = ch0.n_steps * ds_mert.aux_dim * 4
            cand_dim = config.effective_motif_v3_cand_dim(ds_mert)
            v3_one_mode_bytes = ch0.n_steps * 4 * (cand_dim * 4 + 4 * 8 + 1)
            ch0._aux_cache.clear()
            ch0._motif_v3_cand_cache.clear()
            aux_features.precompute_selection_aux(
                [ch0],
                ds_mert,
                max_aux_cache_bytes=aux_one_mode_bytes,
                max_v3_cache_bytes=v3_one_mode_bytes,
                num_workers=1,
            )
            self.assertEqual(len(ch0._aux_cache), 1)
            self.assertEqual(len(ch0._motif_v3_cand_cache), 1)

    def test_precompute_evicts_dual_ssl_per_song_and_trims_periodically(self) -> None:
        """Dual-SSL warming evicts per song and trims every 32; single-SSL retains LRU."""
        import gc

        from stepcovnet.stage2.datasets import chart as chart_mod

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            n_songs = 34
            cache = audio._SongAudioCache(max_songs=96)
            peak_cached = 0
            evict_calls: list[str] = []
            charts = []
            for i in range(n_songs):
                ap = root / f"song_{i}.ogg"
                arr = np.full((60, 8), float(i + 1), dtype=np.float16)

                class _SongLoader:
                    def __init__(self, key: str, data: np.ndarray) -> None:
                        self._song_audio_cache = cache
                        self._song_key = key
                        self._data = data

                    def __call__(self) -> np.ndarray:
                        nonlocal peak_cached
                        out = cache.get_or_load(
                            self._song_key, lambda: self._data.copy()
                        )
                        peak_cached = max(peak_cached, cache.cached_song_count)
                        return out

                    def evict(self) -> bool:
                        evict_calls.append(self._song_key)
                        return cache.evict(self._song_key)

                charts.append(
                    chart_mod.SelectionChart(
                        song_key=f"pack/s{i}",
                        difficulty="hard",
                        meter=8,
                        bpm=140.0,
                        density=2.0,
                        times_sec=np.array([0.1, 0.2, 0.3], dtype=np.float64),
                        beats=np.array([0.25, 0.5, 0.75], dtype=np.float64),
                        arrow_codes=np.array([0, 1, 2], dtype=np.int64),
                        delta_beat_prev=np.array([0.0, 0.25, 0.25], dtype=np.float32),
                        delta_beat_next=np.array([0.25, 0.25, 0.0], dtype=np.float32),
                        beat_phase=np.array([0.25, 0.5, 0.75], dtype=np.float32),
                        hold_states=np.zeros((3, 4), dtype=np.float32),
                        audio_path=str(ap),
                        _song_audio_loader=_SongLoader(f"pack/s{i}", arr),
                    )
                )

            ds_dual = config.SelectionDatasetConfig(
                training_index_path=str(root / "idx.json"),
                data_root=str(root),
                audio_feature_type="mert",
                mert_file_suffix=".mert.npy",
                secondary_mert_file_suffix=".muq.npy",
                audio_radius=1,
                use_mert_accent_input=True,
                use_sustain_to_next_input=False,
                use_motif_input=False,
                mirror_augment=False,
            )
            with mock.patch.object(
                gc, "collect", wraps=gc.collect, autospec=True
            ) as mock_gc:
                aux_features.precompute_selection_aux(
                    charts,
                    ds_dual,
                    include_ddcl_mert_pooled=False,
                    num_workers=1,
                    progress_every_songs=250,
                )
            self.assertEqual(cache.cached_song_count, 0)
            self.assertEqual(peak_cached, 1)
            self.assertEqual(len(evict_calls), n_songs)
            self.assertGreaterEqual(mock_gc.call_count, 1)

            # Single-SSL with need_pooled=False retains its bounded LRU and skips 32-song trim.
            evict_calls.clear()
            for ch in charts:
                ch._mert_accent_cache = None
            ds_single = dataclasses.replace(ds_dual, secondary_mert_file_suffix="")
            with mock.patch.object(
                gc, "collect", wraps=gc.collect, autospec=True
            ) as mock_gc_single:
                aux_features.precompute_selection_aux(
                    charts,
                    ds_single,
                    include_ddcl_mert_pooled=False,
                    num_workers=1,
                    progress_every_songs=250,
                )
            self.assertEqual(cache.cached_song_count, n_songs)
            self.assertEqual(evict_calls, [])
            self.assertEqual(mock_gc_single.call_count, 0)

            # Pooled warming clears any residual pre-populated song-audio cache entries.
            with mock.patch.object(
                gc, "collect", wraps=gc.collect, autospec=True
            ) as mock_gc_clear:
                aux_features.precompute_selection_aux(
                    [charts[0]],
                    ds_single,
                    include_ddcl_mert_pooled=True,
                    save_pooled_to_disk=False,
                    num_workers=1,
                )
            self.assertEqual(cache.cached_song_count, 0)
            self.assertGreaterEqual(mock_gc_clear.call_count, 1)

            # Exception inside _warm_song_group still evicts via finally:.
            boom_chart = charts[0]
            boom_chart._mert_accent_cache = None
            with (
                mock.patch.object(
                    aux_features.motif_audio,
                    "compute_mert_accent_with_means",
                    side_effect=RuntimeError("boom"),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "boom"),
            ):
                aux_features.precompute_selection_aux(
                    [boom_chart],
                    ds_dual,
                    include_ddcl_mert_pooled=False,
                    num_workers=1,
                )
            self.assertEqual(cache.cached_song_count, 0)

    def test_b1_sustain_to_next_and_precompute_numeric_parity(self) -> None:
        """Verify <1e-5 parity for B1 sliced sustain_to_next, song norms, and pooled reuse."""
        rng = np.random.default_rng(17)
        for dtype, shape in (
            (np.float16, (600, 32)),
            (np.float32, (600, 2, 16)),
        ):
            song = rng.standard_normal(shape).astype(dtype)
            # Include boundary timestamps at t=0.0 and near track end.
            times = np.array(
                [0.0, 0.12, 0.45, 1.10, 2.30, 3.80, 5.98, 5.99], dtype=np.float64
            )
            dp = np.array([0.0, 0.25, 0.5, 1.0, 0.25, 0.25, 1.5, 0.5], dtype=np.float32)
            dn = np.array([0.25, 0.5, 1.0, 0.25, 0.25, 1.5, 0.5, 0.0], dtype=np.float32)

            # Reference sustain_to_next with full-song fp32 cast.
            sa = np.asarray(song, dtype=np.float32).reshape(song.shape[0], -1)
            r = 4
            c_idx = np.clip(np.rint(times[:-1] / 0.01).astype(np.int64), 0, 599)
            p_grid = np.clip(c_idx[:, None] + np.arange(0, r + 1)[None, :], 0, 599)
            post_ref = sa[p_grid].mean(axis=1)
            m_idx = np.clip(
                np.rint(0.5 * (times[:-1] + times[1:]) / 0.01).astype(np.int64), 0, 599
            )
            m_grid = np.clip(m_idx[:, None] + np.arange(-2, 3)[None, :], 0, 599)
            mid_ref = sa[m_grid].mean(axis=1)
            np_ref = np.linalg.norm(post_ref, axis=-1)
            nm_ref = np.linalg.norm(mid_ref, axis=-1)
            cos_ref = np.clip(
                np.sum(post_ref * mid_ref, axis=-1) / np.maximum(np_ref * nm_ref, 1e-6),
                -1.0,
                1.0,
            )
            rat_ref = nm_ref / np.maximum(np_ref, 1e-6)

            s2n_direct = motif_audio.compute_sustain_to_next_features(
                song, times, dp, dn, radius=r
            )
            np.testing.assert_allclose(
                s2n_direct[:-1, 0], motif_audio._clipped_zscore(cos_ref), atol=1e-6
            )
            np.testing.assert_allclose(
                s2n_direct[:-1, 1], motif_audio._clipped_zscore(rat_ref), atol=1e-6
            )

            # Sparse vs full song_frame_norms parity + precomputed_post reuse.
            full_norms = motif_audio.compute_song_frame_norms(song)
            sparse_idx = np.array([0, 5, 100, 350, 599], dtype=np.int64)
            sparse_norms = motif_audio.compute_song_frame_norms(
                song, indices=sparse_idx
            )
            np.testing.assert_array_equal(
                sparse_norms[sparse_idx], full_norms[sparse_idx]
            )

            acc_ref = motif_audio.compute_mert_accent_features(song, times, radius=r)
            acc_fast, pre_m, post_m = motif_audio.compute_mert_accent_with_means(
                song, times, radius=r, precomputed_frame_norms=full_norms
            )
            np.testing.assert_allclose(acc_fast, acc_ref, atol=1e-6, rtol=1e-6)
            assert pre_m is not None and post_m is not None
            s2n_reused = motif_audio.compute_sustain_to_next_features(
                song, times, dp, dn, radius=r, precomputed_post=post_m
            )
            np.testing.assert_allclose(s2n_reused, s2n_direct, atol=1e-6, rtol=1e-6)

            # Pooled reuse must match gather_ddcl_mert_pooled_windows bit-for-bit incl. OOB.
            pooled_ref = audio.gather_ddcl_mert_pooled_windows(song, times, radius=r)
            pooled_reused = audio.ddcl_mert_pooled_from_means(
                song, times, pre_m, post_m, radius=r
            )
            np.testing.assert_array_equal(pooled_reused, pooled_ref)

        # End-to-end precompute_selection_aux parity vs individual chart getters.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_cache_dtype="float16",
                audio_radius=3,
                use_mert_accent_input=True,
                use_sustain_to_next_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
            )
            ref_charts = loader.load_selection_split(ds_cfg, split="train")
            fast_charts = loader.load_selection_split(ds_cfg, split="train")
            with mock.patch.dict(os.environ, {aux_disk_cache.AUX_CACHE_ENV_VAR: "0"}):
                aux_features.precompute_selection_aux(
                    fast_charts,
                    ds_cfg,
                    include_ddcl_mert_pooled=True,
                    num_workers=2,
                )
            for ref_c, fast_c in zip(ref_charts, fast_charts, strict=True):
                np.testing.assert_allclose(
                    fast_c.get_mert_accent_features(radius=3),
                    ref_c.get_mert_accent_features(radius=3),
                    atol=1e-5,
                )
                np.testing.assert_allclose(
                    fast_c.get_sustain_to_next_features(radius=3),
                    ref_c.get_sustain_to_next_features(radius=3),
                    atol=1e-5,
                )
                np.testing.assert_array_equal(
                    fast_c.get_ddcl_mert_pooled(radius=3),
                    ref_c.get_ddcl_mert_pooled(radius=3),
                )
                np.testing.assert_array_equal(
                    fast_c.get_motif_index(
                        min_lag_beats=1.0,
                        min_sim=0.0,
                        top_k=4,
                        fallback_min_lag_beats=ds_cfg.active_motif_fallback_min_lag_beats,
                    ).match_idx,
                    ref_c.get_motif_index(
                        min_lag_beats=1.0,
                        min_sim=0.0,
                        top_k=4,
                        fallback_min_lag_beats=ds_cfg.active_motif_fallback_min_lag_beats,
                    ).match_idx,
                )

    def test_b3_disk_cache_hit_miss_and_invalidation(self) -> None:
        """Verify disk cache MISS -> HIT exact equality and config/file invalidation."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            cache_dir = root / "aux_cache"
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            # Add secondary .muq.npy files for Dual-SSL invalidation testing.
            for song_idx, song_id in enumerate(("song_train", "song_val")):
                rng = np.random.default_rng(300 + song_idx)
                muq = rng.normal(size=(1500, _SMALL_MERT_DIM)).astype(np.float32)
                np.save(root / "pack" / song_id / f"{song_id}.muq.npy", muq)

            ds_base = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_cache_dtype="float16",
                audio_radius=2,
                use_mert_accent_input=True,
                use_sustain_to_next_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
            )

            with mock.patch.dict(
                os.environ, {aux_disk_cache.AUX_CACHE_ENV_VAR: str(cache_dir)}
            ):
                # 1. Cold MISS writes both core.npz and pooled.npy.
                c1 = loader.load_selection_split(ds_base, split="train")
                buf_miss = io.StringIO()
                with contextlib.redirect_stdout(buf_miss):
                    aux_features.precompute_selection_aux(
                        c1, ds_base, include_ddcl_mert_pooled=True, num_workers=1
                    )
                self.assertIn("[selection_aux] cache MISS", buf_miss.getvalue())
                key1 = aux_disk_cache.build_cache_key(c1, ds_base, motif_k=4)
                assert key1 is not None
                self.assertTrue((cache_dir / f"{key1}.core.npz").is_file())
                self.assertTrue((cache_dir / f"{key1}.pooled.npy").is_file())

                # 2. Warm HIT loads exact arrays without invoking _song_audio_loader.
                c2 = loader.load_selection_split(ds_base, split="train")

                def _fail_loader() -> np.ndarray:
                    raise AssertionError("Audio loader must not run on cache HIT")

                for ch in c2:
                    ch._song_audio_loader = _fail_loader

                buf_hit = io.StringIO()
                with contextlib.redirect_stdout(buf_hit):
                    aux_features.precompute_selection_aux(
                        c2, ds_base, include_ddcl_mert_pooled=True, num_workers=2
                    )
                self.assertIn("[selection_aux] cache HIT", buf_hit.getvalue())
                for a, b in zip(c1, c2, strict=True):
                    assert a._mert_accent_cache is not None
                    assert b._mert_accent_cache is not None
                    np.testing.assert_array_equal(
                        a._mert_accent_cache[1], b._mert_accent_cache[1]
                    )
                    assert a._sustain_to_next_cache is not None
                    assert b._sustain_to_next_cache is not None
                    np.testing.assert_array_equal(
                        a._sustain_to_next_cache[1], b._sustain_to_next_cache[1]
                    )
                    assert a._ddcl_mert_pooled_cache is not None
                    assert b._ddcl_mert_pooled_cache is not None
                    np.testing.assert_array_equal(
                        a._ddcl_mert_pooled_cache[1], b._ddcl_mert_pooled_cache[1]
                    )
                    assert a._motif_index_cache is not None
                    assert b._motif_index_cache is not None
                    for fld in dataclasses.fields(a._motif_index_cache[1]):
                        va = getattr(a._motif_index_cache[1], fld.name)
                        vb = getattr(b._motif_index_cache[1], fld.name)
                        if va is None:
                            self.assertIsNone(vb)
                        else:
                            np.testing.assert_array_equal(va, vb)
                    np.testing.assert_array_equal(
                        aux_features.build_aux_features(a, ds_base),
                        aux_features.build_aux_features(b, ds_base),
                    )

                # 3. Config invalidation: secondary_mert_file_suffix, motif_min_sim, audio_radius.
                for mutated in (
                    dataclasses.replace(ds_base, secondary_mert_file_suffix=".muq.npy"),
                    dataclasses.replace(ds_base, motif_min_sim=0.5),
                    dataclasses.replace(ds_base, audio_radius=3),
                ):
                    cm = loader.load_selection_split(mutated, split="train")
                    new_key = aux_disk_cache.build_cache_key(cm, mutated, motif_k=4)
                    self.assertNotEqual(new_key, key1)
                    buf_inv = io.StringIO()
                    with contextlib.redirect_stdout(buf_inv):
                        aux_features.precompute_selection_aux(
                            cm, mutated, include_ddcl_mert_pooled=True, num_workers=1
                        )
                    self.assertIn("[selection_aux] cache MISS", buf_inv.getvalue())

                # 4. File mtime/size change invalidates key & forces MISS.
                mert_file = root / "pack" / "song_train" / "song_train.mert.npy"
                new_mert = np.load(mert_file) + 1.0
                np.save(mert_file, new_mert)
                c_mod = loader.load_selection_split(ds_base, split="train")
                self.assertNotEqual(
                    aux_disk_cache.build_cache_key(c_mod, ds_base, motif_k=4), key1
                )

                # 5. Low disk space (< 8 GiB) still caches core.npz but skips pooled.npy.
                low_cache_dir = root / "low_space_cache"
                c_low = loader.load_selection_split(ds_base, split="train")
                usage_tuple = (
                    os.statvfs_result if hasattr(os, "statvfs_result") else tuple
                )
                del usage_tuple
                fake_usage = types.SimpleNamespace(free=4 * 1024 * 1024 * 1024)
                with (
                    mock.patch.dict(
                        os.environ,
                        {aux_disk_cache.AUX_CACHE_ENV_VAR: str(low_cache_dir)},
                    ),
                    mock.patch.object(
                        aux_disk_cache.shutil,
                        "disk_usage",
                        return_value=fake_usage,
                        autospec=True,
                    ),
                ):
                    aux_features.precompute_selection_aux(
                        c_low, ds_base, include_ddcl_mert_pooled=True, num_workers=1
                    )
                    low_key = aux_disk_cache.build_cache_key(c_low, ds_base, motif_k=4)
                    assert low_key is not None
                    self.assertTrue((low_cache_dir / f"{low_key}.core.npz").is_file())
                    self.assertFalse(
                        (low_cache_dir / f"{low_key}.pooled.npy").is_file()
                    )

    def test_b3_atomic_write_disable_switch_and_b4_threadpool_guard(self) -> None:
        """Verify disable switch, unwritable dir, atomic write cleanup, and B4 guard."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
                use_mert_accent_input=True,
                use_sustain_to_next_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
            )

            # 1. STEPCOVNET_AUX_CACHE_DIR=0 disables cache cleanly.
            with mock.patch.dict(os.environ, {aux_disk_cache.AUX_CACHE_ENV_VAR: "0"}):
                self.assertIsNone(aux_disk_cache.resolve_cache_dir())
                charts = loader.load_selection_split(ds_cfg, split="train")
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    aux_features.precompute_selection_aux(
                        charts, ds_cfg, include_ddcl_mert_pooled=True, num_workers=1
                    )
                self.assertNotIn("[selection_aux] cache", buf.getvalue())

            # 2. Unwritable path (pointing at an existing file) safely disables cache.
            blocker = root / "not_a_dir"
            blocker.write_text("x", encoding="utf-8")
            with mock.patch.dict(
                os.environ, {aux_disk_cache.AUX_CACHE_ENV_VAR: str(blocker)}
            ):
                self.assertIsNone(aux_disk_cache.resolve_cache_dir())

            # 3. Atomic write cleans up temp files on failure without leaving corrupt target.
            atomic_dir = root / "atomic"
            atomic_dir.mkdir()
            target = atomic_dir / "bundle.core.npz"

            def _boom(fh: object) -> None:
                fh.write(b"partial")  # type: ignore[attr-defined]
                raise OSError("simulated disk error")

            with self.assertRaises(OSError):
                aux_disk_cache._atomic_write(target, _boom)
            self.assertFalse(target.exists())
            self.assertEqual(list(atomic_dir.iterdir()), [])

            # 4. Corrupt cached .core.npz recovers via cold recompute + B4 threadpoolctl=None.
            corrupt_dir = root / "corrupt_cache"
            corrupt_dir.mkdir()
            with mock.patch.dict(
                os.environ, {aux_disk_cache.AUX_CACHE_ENV_VAR: str(corrupt_dir)}
            ):
                charts = loader.load_selection_split(ds_cfg, split="train")
                ckey = aux_disk_cache.build_cache_key(charts, ds_cfg, motif_k=4)
                assert ckey is not None
                (corrupt_dir / f"{ckey}.core.npz").write_bytes(b"corrupt-zip-bytes")
                with mock.patch.object(aux_features, "threadpoolctl", None):
                    buf_rec = io.StringIO()
                    with contextlib.redirect_stdout(buf_rec):
                        aux_features.precompute_selection_aux(
                            charts, ds_cfg, num_workers=2
                        )
                self.assertIn("[selection_aux] cache MISS", buf_rec.getvalue())
                self.assertIsNotNone(charts[0]._mert_accent_cache)

    def test_build_aux_features_skip_dynamic_cols_bit_exact_static_and_cache(
        self,
    ) -> None:
        """``skip_dynamic_cols=True`` matches all static columns bit-for-bit without poisoning cache."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
                use_mert_accent_input=True,
                use_motif_input=True,
                motif_version=2,
                motif_top_k=4,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_future_rhythm_lookahead=True,
            )
            ch = loader.load_selection_split(ds, split="train")[0]
            ch = dataclasses.replace(ch, panel_recency=None, foot_stance=None)
            a_skip = aux_features.build_aux_features(
                ch, ds, mirror_mode=0, skip_dynamic_cols=True
            )
            a_full = aux_features.build_aux_features(
                ch, ds, mirror_mode=0, skip_dynamic_cols=False
            )
            self.assertEqual(a_skip.shape, a_full.shape)
            dyn_cols = np.zeros((ds.aux_dim,), dtype=bool)
            for sl in (
                ds.hold_state_slice,
                ds.panel_recency_slice,
                ds.motif_slice,
                ds.foot_stance_slice,
            ):
                assert sl is not None
                dyn_cols[sl[0] : sl[1]] = True
            np.testing.assert_array_equal(a_skip[:, ~dyn_cols], a_full[:, ~dyn_cols])
            np.testing.assert_array_equal(a_skip[:, dyn_cols], 0.0)
            # Full call must not be poisoned by earlier skip_dynamic_cols=True call.
            self.assertFalse(np.array_equal(a_skip, a_full))

    def test_precompute_selection_aux_emits_progress_heartbeats(self) -> None:
        """``precompute_selection_aux`` emits song-count heartbeats during cold warms."""
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
                use_mert_accent_input=True,
                use_sustain_to_next_input=True,
                use_motif_input=False,
            )
            charts = loader.load_selection_split(ds, split="train")
            charts.extend(loader.load_selection_split(ds, split="val"))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                aux_features.precompute_selection_aux(
                    charts,
                    ds,
                    max_aux_cache_bytes=0,
                    max_v3_cache_bytes=0,
                    num_workers=1,
                    progress_every_songs=1,
                    progress_every_seconds=0.0,
                )
            out = buf.getvalue()
            self.assertIn("[selection_aux] warmed ", out)
            self.assertIn(" songs (", out)

    def test_pooled_cache_uses_readonly_mmap_when_ram_tight(self) -> None:
        """Large `.pooled.npy` bundles use read-only mmap when host RAM is tight."""
        import gc

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            cache_dir = root / "aux_cache"
            ds = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
                audio_cache_dtype="float16",
                use_mert_accent_input=True,
                use_sustain_to_next_input=True,
                use_motif_input=False,
            )
            with mock.patch.dict(
                os.environ, {aux_disk_cache.AUX_CACHE_ENV_VAR: str(cache_dir)}
            ):
                charts_ref = loader.load_selection_split(ds, split="train")
                aux_features.precompute_selection_aux(
                    charts_ref, ds, include_ddcl_mert_pooled=True, num_workers=1
                )
                ref_arrays = [
                    c._ddcl_mert_pooled_cache[1].copy()
                    for c in charts_ref
                    if c._ddcl_mert_pooled_cache is not None
                ]
                self.assertEqual(len(ref_arrays), len(charts_ref))

                charts_mmap = loader.load_selection_split(ds, split="train")
                with mock.patch.object(
                    aux_disk_cache,
                    "_available_ram_bytes",
                    return_value=1024,
                    autospec=True,
                ):
                    aux_features.precompute_selection_aux(
                        charts_mmap, ds, include_ddcl_mert_pooled=True, num_workers=1
                    )
                for ch, ref in zip(charts_mmap, ref_arrays, strict=True):
                    self.assertIsNotNone(ch._ddcl_mert_pooled_cache)
                    arr = ch._ddcl_mert_pooled_cache[1]  # type: ignore[index]
                    self.assertIsInstance(arr, np.memmap)
                    self.assertFalse(arr.flags.writeable)
                    np.testing.assert_array_equal(arr, ref)
                    ch._ddcl_mert_pooled_cache = None
                del charts_mmap
                gc.collect()

    def test_motif_v3_cand_cache_evicts_under_lru_byte_budget(self) -> None:
        from stepcovnet.stage2.datasets import chart as chart_mod

        chart_mod._MOTIF_V3_LRU.clear()
        chart_mod._MOTIF_V3_LRU_BYTES = 0

        def _make_chart(idx: int) -> chart_mod.SelectionChart:
            n = 16
            return chart_mod.SelectionChart(
                song_key=f"b/s{idx}",
                difficulty="hard",
                meter=8,
                bpm=140.0,
                density=2.0,
                times_sec=np.linspace(0.0, 4.0, n, dtype=np.float32),
                beats=np.linspace(0.0, 8.0, n, dtype=np.float32),
                arrow_codes=np.arange(n, dtype=np.int64) % 4,
                delta_beat_prev=np.full(n, 0.5, dtype=np.float32),
                delta_beat_next=np.full(n, 0.5, dtype=np.float32),
                beat_phase=np.zeros(n, dtype=np.float32),
                hold_states=np.zeros((n, 4), dtype=np.float32),
                audio_path="",
            )

        c1, c2, c3 = _make_chart(1), _make_chart(2), _make_chart(3)
        entry = (
            np.zeros((16, 4, 8), dtype=np.float32),
            np.zeros((16, 4, 4), dtype=np.int64),
            np.zeros((16, 4), dtype=np.bool_),
        )
        one_bytes = chart_mod._motif_v3_entry_nbytes(entry)
        with mock.patch.object(
            chart_mod,
            "_motif_v3_cache_budget_bytes",
            return_value=int(one_bytes * 2.1),
            autospec=True,
        ):
            chart_mod._motif_v3_cache_record(c1, ("k",), entry)
            chart_mod._motif_v3_cache_record(c2, ("k",), entry)
            chart_mod._motif_v3_cache_touch(c1, ("k",))
            chart_mod._motif_v3_cache_record(c3, ("k",), entry)
            self.assertIn(("k",), c1._motif_v3_cand_cache)
            self.assertNotIn(("k",), c2._motif_v3_cand_cache)
            self.assertIn(("k",), c3._motif_v3_cand_cache)
            self.assertLessEqual(chart_mod._MOTIF_V3_LRU_BYTES, int(one_bytes * 2.1))
            chart_mod.clear_motif_v3_cache(c1)
            self.assertEqual(len(c1._motif_v3_cand_cache), 0)
            self.assertEqual(chart_mod._MOTIF_V3_LRU_BYTES, one_bytes)
            chart_mod.clear_motif_v3_cache(c3)
            self.assertEqual(chart_mod._MOTIF_V3_LRU_BYTES, 0)
        chart_mod._MOTIF_V3_LRU.clear()
        chart_mod._MOTIF_V3_LRU_BYTES = 0

    def test_aux_disk_cache_invalidates_extra_sources_mert_sidecar(self) -> None:
        """``build_cache_key`` stats MERT sidecars relative to each ``extra_sources`` root."""
        from stepcovnet.stage2.datasets import chart as chart_mod

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            root_a = root / "corpus_a"
            root_b = root / "corpus_b"
            mert_dir = root / "mert_features"

            audio_a = root_a / "bundle_a" / "song_a" / "song_a.ogg"
            audio_b = root_b / "bundle_b" / "song_b" / "song_b.ogg"
            audio_a.parent.mkdir(parents=True, exist_ok=True)
            audio_b.parent.mkdir(parents=True, exist_ok=True)
            audio_a.write_bytes(b"")
            audio_b.write_bytes(b"")

            mert_a = mert_dir / "bundle_a" / "song_a" / "song_a.mert.npy"
            mert_b = mert_dir / "bundle_b" / "song_b" / "song_b.mert.npy"
            mert_a.parent.mkdir(parents=True, exist_ok=True)
            mert_b.parent.mkdir(parents=True, exist_ok=True)
            np.save(mert_a, np.ones((64, _SMALL_MERT_DIM), dtype=np.float32))
            np.save(mert_b, np.ones((64, _SMALL_MERT_DIM), dtype=np.float32))

            n = 8

            def _make_chart(
                song_key: str, audio_path: pathlib.Path
            ) -> chart_mod.SelectionChart:
                return chart_mod.SelectionChart(
                    song_key=song_key,
                    difficulty="hard",
                    meter=8,
                    bpm=120.0,
                    density=2.0,
                    times_sec=np.linspace(0.05, 0.5, n, dtype=np.float64),
                    beats=np.linspace(0.1, 1.0, n, dtype=np.float64),
                    arrow_codes=np.zeros(n, dtype=np.int64),
                    delta_beat_prev=np.full(n, 0.25, dtype=np.float32),
                    delta_beat_next=np.full(n, 0.25, dtype=np.float32),
                    beat_phase=np.zeros(n, dtype=np.float32),
                    hold_states=np.zeros((n, 4), dtype=np.float32),
                    audio_path=str(audio_path),
                )

            charts = [
                _make_chart("bundle_a/song_a", audio_a),
                _make_chart("bundle_b/song_b", audio_b),
            ]
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(root_a / "index.json"),
                data_root=str(root_a),
                extra_sources=((str(root_b / "index.json"), str(root_b)),),
                audio_feature_type="mert",
                mert_features_dir=str(mert_dir),
                audio_radius=2,
                use_mert_accent_input=True,
                use_sustain_to_next_input=True,
                use_motif_input=False,
            )

            key_before = aux_disk_cache.build_cache_key(charts, ds_cfg, motif_k=4)
            self.assertIsNotNone(key_before)

            # Mutate the extra_sources MERT sidecar (both size and mtime change).
            np.save(mert_b, np.full((80, _SMALL_MERT_DIM), 2.0, dtype=np.float32))
            key_after = aux_disk_cache.build_cache_key(charts, ds_cfg, motif_k=4)
            self.assertNotEqual(key_after, key_before)


def test_aux_features_tempo_octave_and_precompute_edge_cases() -> None:
    from stepcovnet.stage2.datasets import chart as chart_mod

    n = 6
    ch = chart_mod.SelectionChart(
        song_key="b/s",
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=2.0,
        times_sec=np.linspace(0.0, 2.5, n, dtype=np.float64),
        beats=np.linspace(0.0, 5.0, n, dtype=np.float64),
        arrow_codes=np.array([1, 4, 16, 64, 1, 4], dtype=np.int64),
        delta_beat_prev=np.full(n, 1.0, dtype=np.float32),
        delta_beat_next=np.full(n, 1.0, dtype=np.float32),
        beat_phase=np.zeros(n, dtype=np.float32),
        hold_states=np.zeros((n, 4), dtype=np.float32),
        audio_path="",
    )
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="idx.json",
        audio_feature_type="none",
        tempo_octave_aug_prob=1.0,
        tempo_octave_half_min_bpm=100.0,
        tempo_octave_double_max_bpm=160.0,
        use_beat_phase=True,
        use_hold_state_input=True,
        use_panel_recency_input=True,
        use_difficulty_input=True,
        use_density_input=True,
        use_mert_accent_input=False,
        use_motif_input=True,
        motif_version=3,
        motif_top_k=2,
        use_foot_stance_input=True,
        use_sustain_to_next_input=False,
        use_future_rhythm_lookahead=True,
    )
    rng = np.random.default_rng(0)
    assert (
        aux_features.sample_tempo_octave_scale(
            120.0, dataclasses.replace(ds_cfg, tempo_octave_aug_prob=0.0), rng
        )
        == 1.0
    )
    assert aux_features.sample_tempo_octave_scale(0.0, ds_cfg, rng) == 1.0
    assert aux_features.sample_tempo_octave_scale(120.0, ds_cfg, rng) in (0.5, 2.0)
    assert aux_features.sample_tempo_octave_scale(220.0, ds_cfg, rng) == 0.5
    assert aux_features.sample_tempo_octave_scale(80.0, ds_cfg, rng) == 2.0
    ds_narrow = dataclasses.replace(
        ds_cfg, tempo_octave_half_min_bpm=300.0, tempo_octave_double_max_bpm=50.0
    )
    assert aux_features.sample_tempo_octave_scale(120.0, ds_narrow, rng) == 1.0

    cf_empty = np.empty((0, 2, 59), dtype=np.float32)
    assert aux_features.apply_tempo_octave_to_motif_v3(cf_empty, scale=2.0).size == 0
    cf = np.ones((2, 2, 59), dtype=np.float32) * 0.5
    assert aux_features.apply_tempo_octave_to_motif_v3(cf, scale=0.5).shape == cf.shape

    aux_in = aux_features.build_aux_features(ch, ds_cfg)
    assert (
        aux_features.apply_tempo_octave_to_aux(aux_in, ch, ds_cfg, scale=1.0) is aux_in
    )
    assert (
        aux_features.apply_tempo_octave_to_aux(aux_in, ch, ds_cfg, scale=2.0).shape
        == aux_in.shape
    )

    assert aux_features._compute_group_frame_norms(None, [ch]) is None
    assert aux_features._compute_group_frame_norms(np.zeros((0, 4)), [ch]) is None
    assert (
        aux_features._compute_group_frame_norms(
            np.ones((20, 4), dtype=np.float32), [ch]
        )
        is not None
    )
    ch0 = dataclasses.replace(
        ch,
        times_sec=np.empty(0, dtype=np.float64),
        beats=np.empty(0, dtype=np.float64),
        arrow_codes=np.empty(0, dtype=np.int64),
    )
    assert (
        aux_features._compute_group_frame_norms(
            np.ones((500, 4), dtype=np.float32), [ch0]
        )
        is None
    )
    assert (
        aux_features._compute_group_frame_norms(
            np.ones((500, 4), dtype=np.float32), [ch]
        )
        is not None
    )

    aux_features.precompute_selection_aux([ch], ds_cfg, num_workers=1)
    assert ch._aux_cache
    # skip_dynamic_cols=True hits already-cached full base_key.
    assert aux_features.build_aux_features(
        ch, ds_cfg, skip_dynamic_cols=True
    ) is aux_features.build_aux_features(ch, ds_cfg, skip_dynamic_cols=False)
    # apply_tempo_octave_to_motif_v3 with 55 cols (no rhythm context col 58).
    cf55 = np.ones((2, 2, 55), dtype=np.float32) * 0.5
    assert aux_features.apply_tempo_octave_to_motif_v3(cf55, scale=2.0).shape == (
        2,
        2,
        55,
    )
    # apply_tempo_octave_to_aux with minimal flags and motif_version=1 (m_dim < 48).
    ds_v1 = dataclasses.replace(
        ds_cfg,
        use_beat_phase=False,
        use_motif_input=True,
        motif_version=1,
        motif_top_k=1,
        use_foot_stance_input=False,
        use_future_rhythm_lookahead=False,
    )
    a_v1 = aux_features.build_aux_features(ch, ds_v1)
    assert (
        aux_features.apply_tempo_octave_to_aux(a_v1, ch, ds_v1, scale=2.0).shape
        == a_v1.shape
    )
    ds_no_m = dataclasses.replace(
        ds_cfg,
        use_beat_phase=False,
        use_motif_input=False,
    )
    a_nm = aux_features.build_aux_features(ch, ds_no_m)
    assert (
        aux_features.apply_tempo_octave_to_aux(a_nm, ch, ds_no_m, scale=2.0).shape
        == a_nm.shape
    )
    # precompute_selection_aux with num_workers=0, radius=0, v3_cap auto, and already-cached chart.
    song_aud = np.ones((100, 4), dtype=np.float32)
    ch_m = dataclasses.replace(
        ch,
        _song_audio_loader=lambda: song_aud,
    )
    ds_m = dataclasses.replace(
        ds_cfg,
        audio_feature_type="mert",
        audio_radius=0,
        use_mert_accent_input=False,
        use_sustain_to_next_input=False,
        use_motif_input=True,
        motif_version=3,
    )
    with mock.patch.dict(os.environ, {aux_disk_cache.AUX_CACHE_ENV_VAR: "0"}):
        aux_features.precompute_selection_aux(
            [ch_m],
            ds_m,
            max_aux_cache_bytes=0,
            max_v3_cache_bytes=None,
            include_ddcl_mert_pooled=True,
            num_workers=0,
        )
        # Second call hits already-cached chart skip path + pure non-audio early return.
        aux_features.precompute_selection_aux(
            [ch_m],
            ds_m,
            max_aux_cache_bytes=0,
            max_v3_cache_bytes=None,
            include_ddcl_mert_pooled=True,
            num_workers=0,
        )
        # One cached + one uncached chart in same song hits line 728 skip branch.
        ch_m2 = dataclasses.replace(ch_m, difficulty="easy")
        aux_features.precompute_selection_aux(
            [ch_m, ch_m2],
            ds_m,
            max_aux_cache_bytes=0,
            max_v3_cache_bytes=0,
            include_ddcl_mert_pooled=True,
            num_workers=1,
        )
        # Pure non-audio config hits need_any_audio=False early return (line 632).
        ds_pure = dataclasses.replace(
            ds_cfg,
            audio_feature_type="none",
            use_mert_accent_input=False,
            use_sustain_to_next_input=False,
            use_motif_input=False,
        )
        aux_features.precompute_selection_aux([ch], ds_pure, num_workers=1)


if __name__ == "__main__":
    unittest.main()
