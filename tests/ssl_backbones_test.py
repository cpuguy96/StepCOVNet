"""Mirrored fast unit tests for ``stepcovnet.ssl_backbones``."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np

from stepcovnet import ssl_backbones, ssl_features


class SslBackbonesModuleTest(unittest.TestCase):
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
