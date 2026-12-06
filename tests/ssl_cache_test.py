"""Mirrored fast unit tests for ``stepcovnet.ssl_cache``."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np

from stepcovnet import ssl_cache, ssl_features


class SslCacheModuleTest(unittest.TestCase):
    def test_public_all_and_facade_reexports(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in ssl_cache.__all__))
        for sym in ssl_cache.__all__:
            self.assertTrue(hasattr(ssl_cache, sym), msg=sym)
            if sym != "resolve_facade_hook":
                self.assertTrue(hasattr(ssl_features, sym), msg=sym)

    def test_resampling_hash_path_and_atomic_save(self) -> None:
        feats = np.arange(20, dtype=np.float32).reshape(10, 2)
        res_hop = ssl_cache.resample_features_to_hop_grid(feats, audio_duration_sec=0.1)
        self.assertEqual(res_hop.ndim, 2)
        res_n = ssl_cache.resample_features_to_frame_count(feats, 6)
        self.assertEqual(res_n.shape, (6, 2))
        stacked = np.stack([feats, feats + 1.0], axis=1)
        self.assertEqual(
            ssl_cache.resample_stacked_features_to_frame_count(stacked, 5).shape,
            (5, 2, 2),
        )
        self.assertEqual(
            ssl_cache.infer_ssl_backbone_from_suffix(".muq.npy"),
            ssl_cache.SSL_BACKBONE_MUQ,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            audio = pathlib.Path(tmpdir) / "song.ogg"
            audio.write_bytes(b"stepcovnet-audio")
            h1 = ssl_cache.audio_file_sha256(audio)
            self.assertEqual(len(h1), 64)
            cache_p = ssl_cache.mert_hash_cache_path(
                audio, cache_dir=tmpdir, layers=(2, 6), stack_layers=False
            )
            npy_path = pathlib.Path(
                ssl_cache.mert_npy_path(str(audio), features_dir=tmpdir)
            )
            ssl_cache.save_mert_features_atomic(res_n, npy_path, allow_3d=False)
            loaded = ssl_cache.load_mert_features(str(audio), features_dir=tmpdir)
            np.testing.assert_allclose(loaded, res_n)
            self.assertEqual(cache_p.suffix, ".npy")

    def test_bounded_array_lru_cache(self) -> None:
        with self.assertRaises(ValueError):
            ssl_cache.BoundedArrayLruCache(0)
        cache = ssl_cache.BoundedArrayLruCache(max_songs=2)
        loads = 0

        def _load(val: float) -> np.ndarray:
            nonlocal loads
            loads += 1
            return np.array([val], dtype=np.float32)

        a = cache.get_or_load("a", lambda: _load(1.0))
        self.assertFalse(a.flags.writeable)
        self.assertIs(cache.get_or_load("a", lambda: _load(9.0)), a)
        cache.get_or_load("b", lambda: _load(2.0))
        self.assertIs(cache.get_or_load("a", lambda: _load(9.0)), a)
        cache.get_or_load("c", lambda: _load(3.0))
        self.assertEqual(cache.cached_song_count, 2)
        self.assertEqual(loads, 3)
        cache.get_or_load("b", lambda: _load(2.5))
        self.assertEqual(loads, 4)
