from __future__ import annotations

import contextlib
import pathlib
import sys
import tempfile
import types
import unittest
from unittest import mock

import librosa
import numpy as np

from stepcovnet.core import mel_onset
from stepcovnet.ssl import backbones as ssl_backbones
from stepcovnet.ssl import cache as ssl_cache
from stepcovnet.ssl import features as ssl_features


class SslBackbonesModuleTest(unittest.TestCase):
    def setUp(self) -> None:
        ssl_cache.clear_ssl_model_cache(intentional=True)

    def tearDown(self) -> None:
        ssl_cache.clear_ssl_model_cache(intentional=True)

    def test_public_all_and_facade_reexports(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in ssl_backbones.__all__))
        for sym in ssl_backbones.__all__:
            self.assertTrue(hasattr(ssl_backbones, sym), msg=sym)
            self.assertTrue(hasattr(ssl_features, sym), msg=sym)

    def test_load_or_extract_2d_cached_roundtrip(self) -> None:
        calls = 0

        def _fake_extract() -> np.ndarray:
            nonlocal calls
            calls += 1
            return np.full((6, 4), 0.25, dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            audio = pathlib.Path(tmpdir) / "song.ogg"
            audio.write_bytes(b"omar-muq-bytes")
            first = ssl_backbones.load_or_extract_2d_cached(
                str(audio),
                cache_dir=tmpdir,
                model_name="fake-model",
                layers=(2, 6),
                extractor=_fake_extract,
            )
            second = ssl_backbones.load_or_extract_2d_cached(
                str(audio),
                cache_dir=tmpdir,
                model_name="fake-model",
                layers=(2, 6),
                extractor=_fake_extract,
            )
            self.assertEqual(calls, 1)
            np.testing.assert_allclose(first, second)

            bypassed = ssl_backbones.load_or_extract_2d_cached(
                str(audio),
                cache_dir=None,
                model_name="fake-model",
                layers=(2, 6),
                extractor=_fake_extract,
            )
            self.assertEqual(calls, 2)
            np.testing.assert_allclose(bypassed, first)

            cache_path = ssl_cache.mert_hash_cache_path(
                audio,
                cache_dir=tmpdir,
                model_name="fake-model",
                layers=(2, 6),
                stack_layers=False,
            )
            np.save(cache_path, np.array([1.0, 2.0], dtype=np.float32))
            recovered_rank = ssl_backbones.load_or_extract_2d_cached(
                str(audio),
                cache_dir=tmpdir,
                model_name="fake-model",
                layers=(2, 6),
                extractor=_fake_extract,
            )
            self.assertEqual(calls, 3)
            np.testing.assert_allclose(recovered_rank, first)

            cache_path.write_bytes(b"corrupt-npy-bytes")
            recovered_corrupt = ssl_backbones.load_or_extract_2d_cached(
                str(audio),
                cache_dir=tmpdir,
                model_name="fake-model",
                layers=(2, 6),
                extractor=_fake_extract,
            )
            self.assertEqual(calls, 4)
            np.testing.assert_allclose(recovered_corrupt, first)

    def test_require_torch_and_optional_loaders_import_error(self) -> None:
        @contextlib.contextmanager
        def _block_module(name: str):
            sentinel = object()
            prev = sys.modules.get(name, sentinel)
            sys.modules[name] = None  # type: ignore[assignment]
            try:
                yield
            finally:
                if prev is sentinel:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = prev  # type: ignore[assignment]

        with _block_module("torch"), self.assertRaises(ImportError):
            ssl_backbones.require_torch()
        with (
            _block_module("omar_rq"),
            self.assertRaisesRegex(ImportError, r"AGPL-3\.0.*stepcovnet\[omar-rq\]"),
        ):
            ssl_backbones.load_omar_rq_model("omar-missing", "cpu")
        with _block_module("muq"), self.assertRaises(ImportError):
            ssl_backbones.load_muq_model("muq-missing", "cpu")

    def test_load_normalized_mono_audio_empty_and_silent(self) -> None:
        with (
            mock.patch.object(
                librosa,
                "load",
                return_value=(np.array([], dtype=np.float32), 24000),
                autospec=True,
            ),
            self.assertRaises(ValueError),
        ):
            ssl_backbones.load_normalized_mono_audio("/fake/empty.wav", 24000)

        silent = np.zeros(32, dtype=np.float32)
        with mock.patch.object(
            librosa, "load", return_value=(silent, 24000), autospec=True
        ):
            out = ssl_backbones.load_normalized_mono_audio("/fake/silent.wav", 24000)
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(out, silent)

    def test_extract_chunked_ssl_pads_short_tail_chunk(self) -> None:
        seen_sizes: list[int] = []

        def _chunk_fn(chunk: np.ndarray) -> np.ndarray:
            seen_sizes.append(int(chunk.size))
            return np.ones((2, 3), dtype=np.float32)

        wave = np.ones(24100, dtype=np.float32)
        with (
            mock.patch.object(
                librosa, "load", return_value=(wave, 24000), autospec=True
            ),
            mock.patch.object(
                mel_onset, "onset_frame_count", return_value=4, autospec=True
            ),
        ):
            out = ssl_backbones.extract_chunked_ssl_from_audio(
                "/fake/song.wav",
                sample_rate=24000,
                min_chunk_samples=2400,
                chunk_seconds=1.0,
                chunk_fn=_chunk_fn,
            )
        self.assertEqual(out.shape, (4, 3))
        self.assertEqual(seen_sizes, [24000, 2400])

    def test_omar_rq_and_muq_chunk_features_edge_cases(self) -> None:
        import torch

        wave = np.zeros(128, dtype=np.float32)
        with self.assertRaises(ValueError):
            ssl_backbones.omar_rq_chunk_features(
                wave, model=types.SimpleNamespace(), layers=(), device="cpu"
            )
        with self.assertRaises(ValueError):
            ssl_backbones.muq_chunk_features(
                wave, model=types.SimpleNamespace(), layers=(), device="cpu"
            )

        class _Omar3D:
            def extract_embeddings(self, x: torch.Tensor, layers: set[int]):
                del layers
                return torch.ones((int(x.shape[0]), 4, 3), dtype=torch.float32)

        omar_out = ssl_backbones.omar_rq_chunk_features(
            wave, model=_Omar3D(), layers=(2,), device="cpu"
        )
        self.assertEqual(omar_out.shape, (4, 3))

        class _MuQShort:
            def __call__(self, x: torch.Tensor, output_hidden_states: bool = True):
                assert output_hidden_states
                state = torch.ones((int(x.shape[0]), 4, 3), dtype=torch.float32)
                return types.SimpleNamespace(hidden_states=(state,))

        with self.assertRaises(ValueError):
            ssl_backbones.muq_chunk_features(
                wave, model=_MuQShort(), layers=(5,), device="cpu"
            )

    def test_extract_and_save_omar_rq_and_muq_features(self) -> None:
        import torch

        class _FakeOmar:
            sr = 24000

            def extract_embeddings(self, x: torch.Tensor, layers: set[int]):
                return torch.ones(
                    (len(layers), int(x.shape[0]), 4, 3), dtype=torch.float32
                )

        class _FakeMuQ:
            def __call__(self, x: torch.Tensor, output_hidden_states: bool = True):
                assert output_hidden_states
                states = tuple(
                    torch.ones((int(x.shape[0]), 4, 3), dtype=torch.float32)
                    for _ in range(12)
                )
                return types.SimpleNamespace(hidden_states=states)

        wave = np.ones(2400, dtype=np.float32)
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            mock.patch.object(
                librosa, "load", return_value=(wave, 24000), autospec=True
            ),
            mock.patch.object(
                mel_onset, "onset_frame_count", return_value=6, autospec=True
            ),
        ):
            omar_path = str(pathlib.Path(tmpdir) / "omar.npy")
            muq_path = str(pathlib.Path(tmpdir) / "muq.npy")
            self.assertEqual(
                ssl_backbones.extract_and_save_omar_rq_features(
                    "/fake/song.wav",
                    omar_path,
                    model=_FakeOmar(),
                    save_fp16=True,
                ),
                omar_path,
            )
            self.assertEqual(
                ssl_backbones.extract_and_save_muq_features(
                    "/fake/song.wav",
                    muq_path,
                    model=_FakeMuQ(),
                    save_fp16=False,
                ),
                muq_path,
            )
            self.assertEqual(np.load(omar_path).shape, (6, 3))
            self.assertEqual(np.load(omar_path).dtype, np.float16)
            self.assertEqual(np.load(muq_path).shape, (6, 3))
            self.assertEqual(np.load(muq_path).dtype, np.float32)
