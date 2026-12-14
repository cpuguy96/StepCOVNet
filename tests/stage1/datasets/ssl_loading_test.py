from __future__ import annotations

import pathlib
import tempfile
from unittest import mock

import numpy as np

from stepcovnet.slot48 import dataset_cache
from stepcovnet.stage1 import config
from stepcovnet.stage1.datasets import ssl_loading


def test_resolve_secondary_and_tertiary_feature_dims() -> None:
    cfg = config.ItgptDatasetConfig(training_index_path="idx.json")
    assert ssl_loading.resolve_secondary_feature_dim([], cfg) == 0
    assert ssl_loading.resolve_tertiary_feature_dim([], cfg) == 0


def test_lazy_dual_ssl_loader_preserves_page_cache_on_high_ram_when_ssd_full() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        audio = tmp / "song.ogg"
        audio.write_bytes(b"")
        prim = tmp / "song.prim.npy"
        sec = tmp / "song.sec.npy"
        np.save(prim, np.ones((100, 4), dtype=np.float16))
        np.save(sec, np.ones((100, 4), dtype=np.float16))
        beat_times = np.array([0.0, 0.5, 1.0], dtype=np.float64)

        # High RAM + disk below floor -> skip POSIX_FADV_DONTNEED so OS caches raw .npy files.
        low_disk = mock.Mock(free=dataset_cache.MIN_BEAT_CACHE_FREE_BYTES - 1)
        dontneed_high: list[object] = []
        with (
            mock.patch.object(dataset_cache, "read_system_ram_gib", return_value=52.0),
            mock.patch("shutil.disk_usage", return_value=low_disk),
            mock.patch.object(
                dataset_cache,
                "advise_file_dontneed",
                side_effect=dontneed_high.append,
            ),
        ):
            cache = dataset_cache.LazyMertBeatCache(max_songs=4)
            loader = ssl_loading._make_lazy_dual_ssl_loader(
                cache=cache,
                song_key="s1",
                audio_key=str(audio),
                beat_times=beat_times,
                n_frames=4,
                primary_cache_suffix=".prim.npy",
                secondary_cache_suffix=".sec.npy",
                mert_cache_dtype="float16",
                beat_cache_dir=tmp / "ssd",
                preserve_primary_layers=False,
            )
            out = loader(2)
            assert out.shape == (2, 4, 8)
            assert dontneed_high == []

        # Constrained RAM (<=20 GiB) -> drop raw pages even when SSD write is skipped.
        dontneed_low: list[object] = []
        with (
            mock.patch.object(dataset_cache, "read_system_ram_gib", return_value=15.0),
            mock.patch("shutil.disk_usage", return_value=low_disk),
            mock.patch.object(
                dataset_cache,
                "advise_file_dontneed",
                side_effect=dontneed_low.append,
            ),
        ):
            cache2 = dataset_cache.LazyMertBeatCache(max_songs=4)
            loader2 = ssl_loading._make_lazy_dual_ssl_loader(
                cache=cache2,
                song_key="s2",
                audio_key=str(audio),
                beat_times=beat_times,
                n_frames=4,
                primary_cache_suffix=".prim.npy",
                secondary_cache_suffix=".sec.npy",
                mert_cache_dtype="float16",
                beat_cache_dir=tmp / "ssd",
                preserve_primary_layers=False,
            )
            loader2(2)
            assert len(dontneed_low) == 2
