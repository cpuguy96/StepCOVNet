"""Mirrored fast unit tests for ``stepcovnet.ssl_mert``."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np

from stepcovnet import ssl_features, ssl_mert


class SslMertModuleTest(unittest.TestCase):
    def test_public_all_and_facade_reexports(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in ssl_mert.__all__))
        for sym in ssl_mert.__all__:
            self.assertTrue(hasattr(ssl_mert, sym), msg=sym)
            self.assertTrue(hasattr(ssl_features, sym), msg=sym)

    def test_layer_stack_combine_and_save(self) -> None:
        a = np.array([[1.0, 3.0], [2.0, 4.0]], dtype=np.float32)
        b = np.array([[5.0, 7.0], [6.0, 8.0]], dtype=np.float32)
        combined = ssl_mert.combine_mert_layers([a, b])
        self.assertEqual(combined.shape, (2, 2))
        stacked = ssl_mert.stack_mert_layers([a, b])
        self.assertEqual(stacked.shape, (2, 2, 2))
        with self.assertRaises(ValueError):
            ssl_mert.combine_mert_layers([])

        with tempfile.TemporaryDirectory() as tmpdir:
            audio = pathlib.Path(tmpdir) / "song.mp3"
            out_path = ssl_mert.save_mert_features(
                combined,
                str(pathlib.Path(tmpdir) / "out.mert.npy"),
                save_fp16=True,
            )
            self.assertTrue(pathlib.Path(out_path).is_file())
            self.assertEqual(np.load(out_path).dtype, np.float16)
            self.assertFalse(audio.exists())
