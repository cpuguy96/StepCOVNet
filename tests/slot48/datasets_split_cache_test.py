from __future__ import annotations

import json
import os
import pathlib
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

from stepcovnet.baselines.ddcl import config
from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.slot48 import constants, datasets, features


class DdclDatasetsSplitCacheTest(unittest.TestCase):
    """Tests for SSD beat cache concurrency and DrvFS guard behavior."""

    def test_wsl_drvfs_guard_vector_resample_and_ext4_beat_cache(self) -> None:
        # 1. Windows DrvFs (/mnt/<drive>/...) detection & mmap skip on 9P.
        if os.name == "posix":
            self.assertTrue(
                features.is_windows_drvfs_path("/mnt/c/Users/test/song.mert.npy")
            )
            self.assertFalse(
                features.is_windows_drvfs_path("/home/cpuguy/song.mert.npy")
            )
            with tempfile.TemporaryDirectory() as tmpdir:
                local_mert = pathlib.Path(tmpdir) / "song.mert.npy"
                arr = np.ones((10, 4), dtype=np.float32)
                np.save(local_mert, arr)
                with (
                    mock.patch.object(
                        features,
                        "is_windows_drvfs_path",
                        return_value=True,
                        autospec=True,
                    ),
                    mock.patch.object(
                        np, "load", wraps=np.load, autospec=True
                    ) as spy_load,
                ):
                    loaded = features.load_mert_features(
                        pathlib.Path(tmpdir) / "song.ogg", mmap=True
                    )
                self.assertEqual(loaded.shape, (10, 4))
                self.assertIsNone(spy_load.call_args.kwargs.get("mmap_mode"))

        # 2. Vectorized beats_to_mert_tensor exact parity with resample_beat_mert.
        rng = np.random.default_rng(17)
        spec_3d = rng.normal(size=(250, 2, 8)).astype(np.float16)
        beat_times = np.array([0.0, 0.42, 0.89, 1.45, 2.75], dtype=np.float64)
        vec = features.beats_to_mert_tensor(spec_3d, beat_times, n_frames=12)
        loop_ref = np.stack(
            [
                features.resample_beat_mert(
                    spec_3d, float(beat_times[i]), float(beat_times[i + 1]), n_frames=12
                )
                for i in range(beat_times.size - 1)
            ],
            axis=0,
        )
        self.assertEqual(vec.dtype, np.float16)
        np.testing.assert_array_equal(vec, loop_ref)

        # 3. Ext4 beat-aligned MERT cache hits cleanly without re-reading source.
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            song_dir = root / "bundle" / "song"
            song_dir.mkdir(parents=True)
            ext4_dir = root / "ext4_cache"
            audio_path = song_dir / "song.ogg"
            audio_path.write_bytes(b"")
            mert = np.arange(300 * 6, dtype=np.float32).reshape(300, 6)
            np.save(song_dir / "song.mert.npy", mert)
            pack = prep_models.ParsedSongPack(
                schema_version=prep_constants.SCHEMA_VERSION,
                normalized_bundle="bundle",
                normalized_id="song",
                source_pack_relpath="bundle/song",
                source_simfile="song.sm",
                metadata=prep_models.SimfileMetadata(
                    title="song",
                    artist="a",
                    subtitle="",
                    music_filename="song.ogg",
                    offset_sec=0.0,
                    initial_bpm=120.0,
                    bpm_segments=[prep_models.BpmSegment(start_beat=0.0, bpm=120.0)],
                    selectable=True,
                ),
                charts=[
                    prep_models.ParsedChart(
                        summary=prep_models.ChartSummary(
                            stepstype="dance-single",
                            difficulty="hard",
                            difficulty_kind="standard",
                            meter=8,
                            chart_name="",
                            credit="",
                            num_steps=2,
                        ),
                        times_sec=[0.0, 1.0],
                        arrow_rows=["1000", "0100"],
                        column_codes=[64, 16],
                    )
                ],
                default_chart_index=0,
                available_charts=[],
                audio_filename="song.ogg",
                audio_source="music_tag",
                audio_resolved_relpath="song.ogg",
                warnings=[],
            )
            (song_dir / "song.chart.json").write_text(
                json.dumps(pack.as_dict()), encoding="utf-8"
            )
            idx_entries = [
                training_index.TrainingIndexEntry(
                    split="train",
                    normalized_bundle="bundle",
                    normalized_id="song",
                    chart_index=0,
                    output_relpath="bundle/song",
                    difficulty="hard",
                    meter=8,
                    num_steps=2,
                    audio_relpath="bundle/song/song.ogg",
                    chart_relpath="bundle/song/song.chart.json",
                )
            ]
            idx = training_index.TrainingIndex(
                schema_version=prep_constants.SCHEMA_VERSION,
                output_dir=str(root),
                split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
                split_seed=0,
                val_fraction=0.0,
                created_at="2026-12-03T00:00:00Z",
                counts=training_index.TrainingIndexCounts(
                    songs={"train": 1, "val": 0},
                    rows={"train": 1, "val": 0},
                ),
                entries=idx_entries,
            )
            idx_path = root / "training_index.json"
            training_index.save_training_index(idx, idx_path)

            cfg = config.DdclDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                n_frames_per_beat=8,
                memlen=0,
                lazy_mert_cache_size=250,
                mert_cache_dtype=constants.MERT_CACHE_DTYPE_FLOAT16,
            )
            with (
                mock.patch.dict(
                    os.environ,
                    {"STEPCOVNET_EXT4_MERT_CACHE_DIR": str(ext4_dir)},
                ),
                mock.patch.object(
                    datasets, "_read_system_ram_gib", return_value=15.0, autospec=True
                ),
            ):
                charts_1 = datasets.load_split_charts(cfg, "train")
                first_audio = charts_1[0].beat_audio.copy()
                self.assertEqual(first_audio.dtype, np.float16)
                cached_files = list(ext4_dir.glob("*.npy"))
                self.assertEqual(len(cached_files), 1)

                # Second load must read the Ext4 beat cache directly without calling load_mert_features.
                charts_2 = datasets.load_split_charts(cfg, "train")
                with mock.patch.object(
                    features,
                    "load_mert_features",
                    side_effect=AssertionError("should read Ext4 cache"),
                    autospec=True,
                ):
                    second_audio = charts_2[0].beat_audio
                self.assertIsInstance(second_audio, np.memmap)
                np.testing.assert_array_equal(second_audio, first_audio)

            # On <=20 GiB host with local-SSD cache, effective LRU size is capped at 64.
            with mock.patch.object(
                datasets, "_read_system_ram_gib", return_value=15.0, autospec=True
            ):
                self.assertEqual(
                    datasets._effective_lazy_cache_size(250, has_ssd_cache=True), 64
                )
                self.assertEqual(
                    datasets._effective_lazy_cache_size(250, has_ssd_cache=False), 250
                )

            # Non-DrvFS Linux/Colab lazy loading automatically uses XDG_CACHE_HOME/stepcovnet/mert_beats_cache/v1.
            if os.name == "posix":
                xdg_cache = root / "xdg_cache"
                expected_v1_dir = xdg_cache / "stepcovnet" / "mert_beats_cache" / "v1"
                clean_env = {
                    k: v
                    for k, v in os.environ.items()
                    if k
                    not in (
                        "STEPCOVNET_BEAT_MERT_CACHE",
                        "STEPCOVNET_WSL_EXT4_MERT_CACHE",
                        "STEPCOVNET_BEAT_MERT_CACHE_DIR",
                        "STEPCOVNET_EXT4_MERT_CACHE_DIR",
                    )
                }
                clean_env["XDG_CACHE_HOME"] = str(xdg_cache)
                with (
                    mock.patch.dict(os.environ, clean_env, clear=True),
                    mock.patch.object(
                        features,
                        "is_windows_drvfs_path",
                        return_value=False,
                        autospec=True,
                    ),
                    mock.patch.object(
                        datasets.shutil,
                        "disk_usage",
                        return_value=datasets.shutil._ntuple_diskusage(  # type: ignore[attr-defined]
                            100 * 1024**3, 10 * 1024**3, 90 * 1024**3
                        ),
                        autospec=True,
                    ),
                    mock.patch.object(
                        datasets,
                        "_read_system_ram_gib",
                        return_value=12.7,
                        autospec=True,
                    ),
                ):
                    self.assertEqual(
                        datasets._resolve_beat_mert_cache_dir(), expected_v1_dir
                    )
                    charts_col_1 = datasets.load_split_charts(cfg, "train")
                    a1 = charts_col_1[0].beat_audio.copy()
                    self.assertEqual(len(list(expected_v1_dir.glob("*.npy"))), 1)

                    charts_col_2 = datasets.load_split_charts(cfg, "train")
                    with mock.patch.object(
                        features,
                        "load_mert_features",
                        side_effect=AssertionError("should read SSD cache"),
                        autospec=True,
                    ):
                        a2 = charts_col_2[0].beat_audio
                    np.testing.assert_array_equal(a2, a1)

                    # Different beat_times/stream produces a distinct cache key.
                    p_a = datasets._beat_mert_cache_path(
                        expected_v1_dir,
                        song_key="bundle/song",
                        mert_path=song_dir / "song.mert.npy",
                        n_frames=8,
                        mert_cache_dtype="float16",
                        beat_times=np.array([0.0, 0.5, 1.0], dtype=np.float64),
                    )
                    p_b = datasets._beat_mert_cache_path(
                        expected_v1_dir,
                        song_key="bundle/song",
                        mert_path=song_dir / "song.mert.npy",
                        n_frames=8,
                        mert_cache_dtype="float16",
                        beat_times=np.array([0.0, 0.4, 1.0], dtype=np.float64),
                    )
                    self.assertIsNotNone(p_a)
                    self.assertIsNotNone(p_b)
                    self.assertNotEqual(p_a, p_b)

                # Opt-outs and <15 GiB disk disable automatic cache cleanly.
                with mock.patch.dict(
                    os.environ,
                    {**clean_env, "STEPCOVNET_BEAT_MERT_CACHE": "0"},
                    clear=True,
                ):
                    self.assertIsNone(datasets._resolve_beat_mert_cache_dir())
                with mock.patch.dict(
                    os.environ,
                    {**clean_env, "STEPCOVNET_WSL_EXT4_MERT_CACHE": "0"},
                    clear=True,
                ):
                    self.assertIsNone(datasets._resolve_beat_mert_cache_dir())
                # Populated SSD caches remain readable below 15 GiB, while fresh/empty
                # caches still respect the 15 GiB disk-free floor.
                with (
                    mock.patch.dict(os.environ, clean_env, clear=True),
                    mock.patch.object(
                        features,
                        "is_windows_drvfs_path",
                        return_value=False,
                        autospec=True,
                    ),
                    mock.patch.object(
                        datasets.shutil,
                        "disk_usage",
                        return_value=datasets.shutil._ntuple_diskusage(  # type: ignore[attr-defined]
                            20 * 1024**3, 10 * 1024**3, 10 * 1024**3
                        ),
                        autospec=True,
                    ),
                ):
                    self.assertEqual(
                        datasets._resolve_beat_mert_cache_dir(),
                        xdg_cache / "stepcovnet" / "mert_beats_cache" / "v1",
                    )
                    empty_xdg = root / "empty_xdg_cache"
                    with mock.patch.dict(
                        os.environ,
                        {**clean_env, "XDG_CACHE_HOME": str(empty_xdg)},
                        clear=True,
                    ):
                        self.assertIsNone(datasets._resolve_beat_mert_cache_dir())

    def test_lazy_cache_rlock_and_concurrent_ssd_beat_cache_writes(self) -> None:
        cache = datasets._LazyMertBeatCache(max_songs=2)
        self.assertIsInstance(cache._lock, type(threading.RLock()))
        with cache._lock:
            val = cache.get_or_load(
                "b/reentrant",
                lambda: np.ones((2, 4, 8), dtype=np.float16),
            )
            self.assertEqual(cache.cached_song_count, 1)
            self.assertEqual(val.shape, (2, 4, 8))

        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            beat_cache_dir = root / "ssd_cache"
            audio_key = root / "song"
            mert_path = audio_key.with_suffix(".mert.npy")
            raw_mert = np.arange(32 * 16, dtype=np.float32).reshape(32, 16)
            np.save(mert_path, raw_mert)
            beat_times = np.array([0.0, 0.25, 0.5, 0.75], dtype=np.float64)

            replace_sources: list[str] = []
            replace_lock = threading.Lock()
            orig_replace = pathlib.Path.replace

            def _spy_replace(self_path: pathlib.Path, target: pathlib.Path):
                if target.parent == beat_cache_dir:
                    with replace_lock:
                        replace_sources.append(str(self_path))
                return orig_replace(self_path, target)

            results: list[np.ndarray] = []
            errors: list[BaseException] = []
            barrier = threading.Barrier(4)

            def _worker() -> None:
                try:
                    local_cache = datasets._LazyMertBeatCache(max_songs=2)
                    loader = datasets._make_lazy_song_loader(
                        cache=local_cache,
                        song_key="bundle/concurrent_song",
                        audio_key=str(audio_key),
                        beat_times=beat_times,
                        n_frames=8,
                        mert_cache_suffix=".mert.npy",
                        mert_cache_dtype="float16",
                        beat_cache_dir=beat_cache_dir,
                    )
                    barrier.wait(timeout=5.0)
                    arr = loader(3).copy()
                    with replace_lock:
                        results.append(arr)
                except BaseException as exc:
                    with replace_lock:
                        errors.append(exc)

            with mock.patch.object(
                pathlib.Path, "replace", autospec=True, side_effect=_spy_replace
            ):
                threads = [threading.Thread(target=_worker) for _ in range(4)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=10.0)

            self.assertEqual(errors, [])
            self.assertEqual(len(results), 4)
            for res in results[1:]:
                np.testing.assert_array_equal(res, results[0])
            self.assertGreaterEqual(len(replace_sources), 1)
            self.assertTrue(
                all(
                    f".{os.getpid()}." in src and ".tmp.npy" in src
                    for src in replace_sources
                ),
                msg=f"Unexpected beat-cache replace sources: {replace_sources!r}",
            )
            self.assertEqual(list(beat_cache_dir.glob(".*.tmp.npy")), [])


if __name__ == "__main__":
    unittest.main()
