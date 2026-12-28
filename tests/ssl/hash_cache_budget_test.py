from __future__ import annotations

import os
import pathlib
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

from stepcovnet.core import disk_cache
from stepcovnet.ssl import backbones as ssl_backbones
from stepcovnet.ssl import features as ssl_features


class SslHashCacheBudgetTest(unittest.TestCase):
    def test_mert_and_muq_hash_caches_prune_stale_entries_over_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            audio = root / "song.wav"
            audio.write_bytes(b"RIFF-fake-audio-for-budget-pruning")
            cache_dir = root / "mert_cache"
            cache_dir.mkdir()
            stale_mert = cache_dir / "old_stale_entry.mert.npy"
            np.save(stale_mert, np.zeros((32, 16), dtype=np.float32))
            old_ts = time.time() - 3600.0
            os.utime(stale_mert, (old_ts, old_ts))

            expected = np.ones((4, 8), dtype=np.float32)
            tiny_gib = str(128.0 / float(1024**3))
            with (
                mock.patch.dict(
                    os.environ, {disk_cache.BEAT_MERT_CACHE_MAX_GIB_ENV_VAR: tiny_gib}
                ),
                mock.patch.object(
                    ssl_features,
                    "extract_mert_features_from_audio",
                    return_value=expected,
                    autospec=True,
                ),
            ):
                out_mert = ssl_features.load_or_extract_mert_features_cached(
                    str(audio), cache_dir=cache_dir
                )
                np.testing.assert_allclose(out_mert, expected)
                self.assertFalse(stale_mert.exists())
                self.assertEqual(len(list(cache_dir.glob("*.npy"))), 1)

            stale_muq = cache_dir / "old_stale_muq.mert.npy"
            np.save(stale_muq, np.zeros((32, 16), dtype=np.float32))
            os.utime(stale_muq, (old_ts, old_ts))
            with (
                mock.patch.dict(
                    os.environ, {disk_cache.BEAT_MERT_CACHE_MAX_GIB_ENV_VAR: tiny_gib}
                ),
                mock.patch.object(
                    ssl_backbones,
                    "extract_muq_features_from_audio",
                    return_value=expected,
                    autospec=True,
                ),
            ):
                out_muq = ssl_backbones.load_or_extract_muq_features_cached(
                    str(audio), cache_dir=cache_dir
                )
                np.testing.assert_allclose(out_muq, expected)
                self.assertFalse(stale_muq.exists())


if __name__ == "__main__":
    unittest.main()
