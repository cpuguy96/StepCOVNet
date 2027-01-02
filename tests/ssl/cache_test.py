from __future__ import annotations

import contextlib
import io
import pathlib
import sys
import tempfile
import unittest
import weakref
from unittest import mock

import numpy as np

from stepcovnet.ssl import cache as ssl_cache
from stepcovnet.ssl import features as ssl_features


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

    def test_bounded_ssl_model_cache_lru_cuda_offload_and_warning(self) -> None:
        with self.assertRaises(ValueError):
            ssl_cache.BoundedSslModelCache(0)

        cache = ssl_cache.BoundedSslModelCache(max_models=2)
        loads: list[tuple[str, str, str]] = []

        class _FakeModule:
            def __init__(self, tag: str) -> None:
                self.tag = tag
                self.moves: list[str] = []

            def to(self, dev: str) -> _FakeModule:
                self.moves.append(dev)
                return self

        created: dict[str, _FakeModule] = {}

        def _make_loader(bb: str, name: str):
            def _load(dev: str) -> _FakeModule:
                loads.append((bb, name, dev))
                mod = _FakeModule(f"{bb}:{name}")
                created[name] = mod
                return mod

            return _load

        m1 = cache.get_or_load("mert", "m1", "cuda", _make_loader("mert", "m1"))
        self.assertIs(
            cache.get_or_load("mert", "m1", "cuda", _make_loader("mert", "m1")), m1
        )
        self.assertEqual(len(loads), 1)
        self.assertEqual(cache.cold_load_count("mert", "m1"), 1)

        # Switching to another CUDA backbone offloads m1 to CPU before loading m2.
        m2 = cache.get_or_load("muq", "m2", "cuda", _make_loader("muq", "m2"))
        self.assertIn("cpu", m1.moves)
        self.assertEqual(cache.cached_model_count, 2)

        # Switching back to m1 offloads m2 to CPU and moves m1 back to CUDA (no cold load).
        m1_again = cache.get_or_load("mert", "m1", "cuda", _make_loader("mert", "m1"))
        self.assertIs(m1_again, m1)
        self.assertIn("cpu", m2.moves)
        self.assertEqual(m1.moves[-1], "cuda")
        self.assertEqual(len(loads), 2)

        # Exceeding max_models=2 evicts LRU (m2); reloading m2 emits [PERF WARNING].
        cache.get_or_load("omar_rq", "m3", "cpu", _make_loader("omar_rq", "m3"))
        self.assertEqual(cache.cached_model_count, 2)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cache.get_or_load("muq", "m2", "cpu", _make_loader("muq", "m2"))
        self.assertIn("[PERF WARNING]", buf.getvalue())
        self.assertIn("muq", buf.getvalue())
        self.assertIn("2x", buf.getvalue())

        # Unintentional clear keeps warning active; intentional=True resets counters.
        ref_m3 = weakref.ref(created["m3"])
        created.clear()
        cache.clear(intentional=False)
        self.assertEqual(cache.cached_model_count, 0)
        self.assertIsNone(ref_m3())
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            cache.get_or_load("omar_rq", "m3", "cpu", _make_loader("omar_rq", "m3"))
        self.assertIn("[PERF WARNING]", buf2.getvalue())

        cache.clear(intentional=True)
        buf3 = io.StringIO()
        with contextlib.redirect_stdout(buf3):
            cache.get_or_load("omar_rq", "m3", "cpu", _make_loader("omar_rq", "m3"))
        self.assertEqual(buf3.getvalue(), "")

    def test_resample_align_endpoint_opt_in_and_default_unchanged(self) -> None:
        feats = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
        legacy = ssl_cache.resample_features_to_frame_count(feats, 4)
        # Legacy endpoint=False extrapolates the last frame past [0, 0.015].
        np.testing.assert_allclose(legacy[-1], np.array([4.0, 5.0], dtype=np.float32))

        aligned = ssl_cache.resample_features_to_frame_count(
            feats, 4, align_endpoint=True
        )
        np.testing.assert_allclose(
            aligned,
            np.array(
                [
                    [0.0, 1.0],
                    [2.0 / 3.0, 5.0 / 3.0],
                    [4.0 / 3.0, 7.0 / 3.0],
                    [2.0, 3.0],
                ],
                dtype=np.float32,
            ),
            rtol=1e-5,
            atol=1e-5,
        )

        stacked = np.stack([feats, feats + 10.0], axis=1)
        stacked_legacy = ssl_cache.resample_stacked_features_to_frame_count(stacked, 4)
        np.testing.assert_allclose(stacked_legacy[:, 0, :], legacy)
        stacked_aligned = ssl_cache.resample_stacked_features_to_frame_count(
            stacked, 4, align_endpoint=True
        )
        np.testing.assert_allclose(stacked_aligned[:, 0, :], aligned)

        with tempfile.TemporaryDirectory() as tmpdir:
            audio = pathlib.Path(tmpdir) / "song.ogg"
            audio.write_bytes(b"stepcovnet-audio")
            h_default = ssl_cache.mert_hash_cache_path(audio, cache_dir=tmpdir)
            h_explicit_false = ssl_cache.mert_hash_cache_path(
                audio, cache_dir=tmpdir, align_endpoint=False
            )
            h_aligned = ssl_cache.mert_hash_cache_path(
                audio, cache_dir=tmpdir, align_endpoint=True
            )
            self.assertEqual(h_default, h_explicit_false)
            self.assertNotEqual(h_default, h_aligned)

    def test_bounded_array_lru_cache_clear_and_reentrant_insert(self) -> None:
        cache = ssl_cache.BoundedArrayLruCache(max_songs=2)
        first_arr = np.array([1.0], dtype=np.float32)
        second_arr = np.array([2.0], dtype=np.float32)

        def _reentrant_loader() -> np.ndarray:
            stored = cache.get_or_load("k", lambda: first_arr.copy())
            self.assertIs(stored.dtype, first_arr.dtype)
            return second_arr.copy()

        result = cache.get_or_load("k", _reentrant_loader)
        np.testing.assert_allclose(result, first_arr)
        self.assertEqual(cache.cached_song_count, 1)
        self.assertFalse(cache.evict("missing"))
        cache.get_or_load("keep", lambda: second_arr.copy())
        self.assertTrue(cache.evict("k"))
        self.assertFalse(cache.evict("k"))
        self.assertEqual(cache.cached_song_count, 1)
        cache.clear()
        self.assertEqual(cache.cached_song_count, 0)

    def test_resampling_edge_cases_and_atomic_save_errors(self) -> None:
        single = np.array([[3.0, 4.0]], dtype=np.float32)
        tiled = ssl_cache.resample_features_to_frame_count(single, 4)
        self.assertEqual(tiled.shape, (4, 2))
        np.testing.assert_allclose(tiled, np.tile(single, (4, 1)))

        multi = np.array([[1.0, 2.0], [5.0, 6.0]], dtype=np.float32)
        one_frame = ssl_cache.resample_features_to_frame_count(multi, 1)
        np.testing.assert_allclose(one_frame, multi[:1])

        with self.assertRaises(ValueError):
            ssl_cache.resample_stacked_features_to_frame_count(multi, 4)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = pathlib.Path(tmpdir) / "bad.npy"
            with self.assertRaises(ValueError):
                ssl_cache.save_mert_features_atomic(
                    np.zeros(4, dtype=np.float32), out_path, allow_3d=False
                )
            with (
                mock.patch.object(
                    pathlib.Path,
                    "replace",
                    side_effect=OSError("rename failed"),
                    autospec=True,
                ),
                self.assertRaises(OSError),
            ):
                ssl_cache.save_mert_features_atomic(multi, out_path, allow_3d=False)
            self.assertEqual(list(pathlib.Path(tmpdir).iterdir()), [])

    def test_bounded_ssl_model_cache_device_edge_cases(self) -> None:
        import torch

        cache = ssl_cache.BoundedSslModelCache(max_models=2)
        bundle_plain = object()
        got = cache.get_or_load("mert", "plain", None, lambda _dev: bundle_plain)
        self.assertIs(got, bundle_plain)
        # Moving a plain bundle without .to() and skipping CPU entry on CUDA load.
        cache.get_or_load("mert", "plain", "cuda", lambda _dev: bundle_plain)
        cache.get_or_load("muq", "cpu-only", "cpu", lambda _dev: object())
        cache.get_or_load("omar_rq", "cuda-only", "cuda", lambda _dev: object())
        self.assertTrue(cache.offload_cuda_models())
        self.assertFalse(cache.offload_cuda_models())
        self.assertFalse(ssl_cache.offload_ssl_models_to_cpu())

        with mock.patch.object(
            torch.cuda, "is_available", return_value=False, autospec=True
        ):
            self.assertEqual(cache.clear(intentional=True), 2)

        cache.get_or_load("mert", "no-torch", "cpu", lambda _dev: object())
        prev_torch = sys.modules.get("torch")
        sys.modules["torch"] = None  # type: ignore[assignment]
        try:
            self.assertEqual(cache.clear(intentional=True), 1)
        finally:
            if prev_torch is None:
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = prev_torch
