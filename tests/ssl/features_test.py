import contextlib
import io
import os
import pathlib
import sys
import tempfile
import types
import unittest
import weakref
from unittest import mock

import librosa
import numpy as np

from stepcovnet.core import constants, mel_onset
from stepcovnet.dataset_prep import pairing
from stepcovnet.ssl import features as ssl_features

_MERT_LOAD_RETURN = (types.SimpleNamespace(), types.SimpleNamespace())


class SslFeaturesTest(unittest.TestCase):
    def test_mert_npy_path_beside_audio(self):
        path = ssl_features.mert_npy_path("/music/song.mp3")
        self.assertEqual(
            pathlib.Path(path),
            pathlib.Path("/music/song.mert.npy"),
        )

    def test_mert_npy_path_with_features_dir_preserves_relative_layout(self):
        path = ssl_features.mert_npy_path(
            "/data/train/sub/song.mp3",
            features_dir="/cache/mert",
            data_root="/data/train",
        )
        self.assertEqual(
            pathlib.Path(path),
            pathlib.Path("/cache/mert") / "sub" / "song.mert.npy",
        )

    def test_resample_features_to_hop_grid_upsamples(self):
        features = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]], dtype=np.float32)
        out = ssl_features.resample_features_to_hop_grid(
            features, audio_duration_sec=0.3
        )
        self.assertEqual(out.shape, (30, 2))
        self.assertAlmostEqual(float(out[0, 0]), 0.0, places=5)
        self.assertGreater(float(out[-1, 0]), float(out[0, 0]))

    def test_resample_features_to_hop_grid_single_frame(self):
        features = np.array([[1.0, 2.0]], dtype=np.float32)
        out = ssl_features.resample_features_to_hop_grid(
            features, audio_duration_sec=1.0
        )
        self.assertEqual(out.shape, (100, 2))
        np.testing.assert_allclose(out[:, 0], 1.0)
        np.testing.assert_allclose(out[:, 1], 2.0)

    def test_resample_features_invalid_shape_raises(self):
        with self.assertRaises(ValueError):
            ssl_features.resample_features_to_hop_grid(
                np.zeros((3, 4, 5), dtype=np.float32),
                audio_duration_sec=1.0,
            )

    def test_save_and_load_mert_features_roundtrip(self):
        features = np.random.randn(50, constants.MERT_HIDDEN_SIZE).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmpdir:
            audio_path = pathlib.Path(tmpdir) / "track.wav"
            out_path = ssl_features.mert_npy_path(audio_path)
            ssl_features.save_mert_features(features, out_path)
            loaded = ssl_features.load_mert_features(audio_path)
            np.testing.assert_allclose(loaded, features)

    def test_load_mert_features_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            ssl_features.load_mert_features("/no/such/song.mp3")

    def test_save_mert_features_invalid_shape_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir, self.assertRaises(ValueError):
            ssl_features.save_mert_features(
                np.zeros((2, 3, 4), dtype=np.float32),
                pathlib.Path(tmpdir) / "bad.mert.npy",
            )

    def test_load_mert_features_invalid_shape_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            audio_path = pathlib.Path(tmpdir) / "track.wav"
            bad = np.zeros((2, 3, 4), dtype=np.float32)
            np.save(ssl_features.mert_npy_path(audio_path), bad)
            with self.assertRaises(ValueError):
                ssl_features.load_mert_features(audio_path)

    def test_extract_mert_features_from_audio_with_mocks(self):
        fake_hidden = np.random.randn(10, constants.MERT_HIDDEN_SIZE).astype(np.float32)
        fake_waveform = np.random.randn(24000).astype(np.float32)
        mock_model, mock_processor = _MERT_LOAD_RETURN
        with (
            mock.patch.object(
                librosa, "load", return_value=(fake_waveform, 24000), autospec=True
            ),
            mock.patch.object(
                ssl_features,
                "_load_mert_model",
                return_value=(mock_model, mock_processor),
                autospec=True,
            ),
            mock.patch.object(
                ssl_features,
                "_mert_hidden_states_for_chunk",
                return_value=fake_hidden,
                autospec=True,
            ),
            mock.patch.object(
                mel_onset,
                "onset_frame_count",
                return_value=100,
                autospec=True,
            ),
        ):
            out = ssl_features.extract_mert_features_from_audio("/fake/song.mp3")
        self.assertEqual(out.shape[1], constants.MERT_HIDDEN_SIZE)
        self.assertEqual(out.shape[0], 100)

    def test_extract_and_save_mert_features_with_mocks(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = pathlib.Path(tmpdir) / "song.mert.npy"
            with mock.patch.object(
                ssl_features,
                "extract_mert_features_from_audio",
                return_value=np.ones((5, constants.MERT_HIDDEN_SIZE), dtype=np.float32),
                autospec=True,
            ):
                written = ssl_features.extract_and_save_mert_features(
                    "/fake/song.mp3",
                    out_path,
                )
            self.assertEqual(pathlib.Path(written), out_path)
            loaded = np.load(out_path)
            self.assertEqual(loaded.shape, (5, constants.MERT_HIDDEN_SIZE))

    def test_resample_features_to_hop_grid_same_length(self):
        features = np.random.randn(100, 4).astype(np.float32)
        out = ssl_features.resample_features_to_hop_grid(
            features, audio_duration_sec=1.0
        )
        np.testing.assert_allclose(out, features)

    def test_resample_features_to_frame_count_upsamples(self):
        features = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
        out = ssl_features.resample_features_to_frame_count(features, 4)
        self.assertEqual(out.shape, (4, 2))
        self.assertAlmostEqual(float(out[0, 0]), 0.0, places=5)
        self.assertGreater(float(out[-1, 0]), float(out[0, 0]))

    def test_resample_features_to_frame_count_same_length(self):
        features = np.random.randn(50, 8).astype(np.float32)
        out = ssl_features.resample_features_to_frame_count(features, 50)
        np.testing.assert_allclose(out, features)

    def test_resample_features_to_frame_count_invalid_shape_raises(self):
        with self.assertRaises(ValueError):
            ssl_features.resample_features_to_frame_count(
                np.zeros((2, 3, 4), dtype=np.float32),
                10,
            )

    def test_extract_mert_features_concatenates_multiple_chunks(self):
        fake_waveform = np.random.randn(48000).astype(np.float32)
        chunk_a = np.ones((5, constants.MERT_HIDDEN_SIZE), dtype=np.float32)
        chunk_b = np.ones((5, constants.MERT_HIDDEN_SIZE), dtype=np.float32) * 2.0
        with (
            mock.patch.object(
                librosa, "load", return_value=(fake_waveform, 24000), autospec=True
            ),
            mock.patch.object(
                ssl_features,
                "_load_mert_model",
                return_value=_MERT_LOAD_RETURN,
                autospec=True,
            ),
            mock.patch.object(
                ssl_features,
                "_mert_hidden_states_for_chunk",
                side_effect=[chunk_a, chunk_b],
                autospec=True,
            ),
            mock.patch.object(
                mel_onset,
                "onset_frame_count",
                return_value=200,
                autospec=True,
            ),
        ):
            out = ssl_features.extract_mert_features_from_audio("/fake/song.mp3")
        self.assertEqual(out.shape[0], 200)
        self.assertEqual(out.shape[1], constants.MERT_HIDDEN_SIZE)

    def test_extract_mert_features_pads_short_final_chunk(self):
        chunk_samples = int(
            ssl_features.MERT_CHUNK_SECONDS * ssl_features.MERT_SAMPLE_RATE
        )
        fake_waveform = np.random.randn(chunk_samples + 1).astype(np.float32)
        chunk_sizes: list[int] = []

        def capture_chunk(waveform, **_kwargs):
            chunk_sizes.append(int(waveform.size))
            return np.zeros((1, constants.MERT_HIDDEN_SIZE), dtype=np.float32)

        with (
            mock.patch.object(
                librosa, "load", return_value=(fake_waveform, 24000), autospec=True
            ),
            mock.patch.object(
                ssl_features,
                "_load_mert_model",
                return_value=_MERT_LOAD_RETURN,
                autospec=True,
            ),
            mock.patch.object(
                ssl_features,
                "_mert_hidden_states_for_chunk",
                side_effect=capture_chunk,
                autospec=True,
            ),
            mock.patch.object(
                mel_onset,
                "onset_frame_count",
                return_value=200,
                autospec=True,
            ),
        ):
            ssl_features.extract_mert_features_from_audio("/fake/song.mp3")
        self.assertEqual(len(chunk_sizes), 2)
        self.assertGreaterEqual(chunk_sizes[1], ssl_features.MIN_MERT_CHUNK_SAMPLES)

    def test_require_ssl_deps_import_error(self):
        import builtins

        real_import = builtins.__import__

        def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "torch":
                raise ImportError("no torch")
            return real_import(name, globals, locals, fromlist, level)

        with (
            mock.patch.object(
                builtins, "__import__", side_effect=fake_import, autospec=True
            ),
            self.assertRaises(ImportError),
        ):
            ssl_features._require_ssl_deps()

    def test_extract_mert_features_from_audio_empty_raises(self):
        with (
            tempfile.NamedTemporaryFile(suffix=".wav") as tmp,
            mock.patch.object(
                librosa, "load", return_value=(np.array([]), 24000), autospec=True
            ),
            self.assertRaises(ValueError),
        ):
            ssl_features.extract_mert_features_from_audio(tmp.name)

    def test_mert_hidden_states_for_empty_chunk(self):
        model, processor = _MERT_LOAD_RETURN
        out = ssl_features._mert_hidden_states_for_chunk(
            np.array([], dtype=np.float32),
            model=model,
            processor=processor,
            layer=0,
            device="cpu",
        )
        self.assertEqual(out.shape, (0, constants.MERT_HIDDEN_SIZE))


class ListAudioChartPairsTest(unittest.TestCase):
    def test_list_audio_chart_pairs_finds_files(self):
        test_data_dir = pathlib.Path(__file__).resolve().parents[1] / "testdata"
        pairs = pairing.list_audio_chart_pairs(test_data_dir)
        self.assertGreater(len(pairs), 0)
        for audio_path, chart_path in pairs:
            self.assertTrue(pathlib.Path(audio_path).is_file())
            self.assertTrue(pathlib.Path(chart_path).is_file())
            self.assertEqual(
                pathlib.Path(audio_path).stem,
                pathlib.Path(chart_path).stem.split(".")[0],
            )


class CombineMertLayersTest(unittest.TestCase):
    def test_single_layer_is_identity_and_multi_layer_normalizes_scale(self):
        a = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
        np.testing.assert_allclose(ssl_features.combine_mert_layers([a]), a)
        # Scaling layer b by 100x must not dominate the average after per-layer norm.
        b = a * 100.0
        combined = ssl_features.combine_mert_layers([a, b])
        expected = (a - a.mean(axis=-1, keepdims=True)) / a.std(axis=-1, keepdims=True)
        np.testing.assert_allclose(combined, expected, rtol=1e-5, atol=1e-5)
        self.assertTrue(
            ssl_features.mert_npy_path(
                "songs/track.ogg", suffix=".mert_l2_6_10.npy"
            ).endswith("track.mert_l2_6_10.npy")
        )
        with self.assertRaises(ValueError):
            ssl_features.combine_mert_layers([])

    def test_stack_mert_layers_resample_and_fp16_save(self):
        a = np.array([[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]], dtype=np.float32)
        b = a * 50.0
        stacked = ssl_features.stack_mert_layers([a, b])
        self.assertEqual(stacked.shape, (2, 2, 4))
        np.testing.assert_allclose(stacked[:, 0, :], stacked[:, 1, :], atol=1e-5)
        resampled = ssl_features.resample_stacked_features_to_frame_count(stacked, 5)
        self.assertEqual(resampled.shape, (5, 2, 4))
        with tempfile.TemporaryDirectory() as tmpdir:
            out = pathlib.Path(tmpdir) / "song.mert_stack_l0_2.npy"
            ssl_features.save_mert_features(
                resampled, str(out), allow_3d=True, save_fp16=True
            )
            loaded = np.load(out)
            self.assertEqual(loaded.shape, (5, 2, 4))
            self.assertEqual(loaded.dtype, np.float16)


class MertHashCacheTest(unittest.TestCase):
    def test_hash_cache_hits_on_repeat_and_invalidates_on_audio_or_layer_change(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            audio = tmp / "song.ogg"
            audio.write_bytes(b"audio-bytes-v1")
            cache_dir = tmp / "mert_cache"

            expected = np.arange(24, dtype=np.float32).reshape(6, 4)
            with mock.patch.object(
                ssl_features,
                "extract_mert_features_from_audio",
                return_value=expected,
                autospec=True,
            ) as mock_extract:
                first = ssl_features.load_or_extract_mert_features_cached(
                    str(audio),
                    cache_dir=cache_dir,
                    layers=(2, 6, 10, 16),
                )
                second = ssl_features.load_or_extract_mert_features_cached(
                    str(audio),
                    cache_dir=cache_dir,
                    layers=(2, 6, 10, 16),
                )
                self.assertEqual(mock_extract.call_count, 1)
                np.testing.assert_allclose(first, expected)
                np.testing.assert_allclose(second, expected)

                # Cache file must be stored as float32 (never float16).
                cache_path = ssl_features.mert_hash_cache_path(
                    audio, cache_dir=cache_dir, layers=(2, 6, 10, 16)
                )
                self.assertTrue(cache_path.is_file())
                self.assertEqual(np.load(cache_path).dtype, np.float32)

                # Different layers miss cache and trigger fresh extraction.
                ssl_features.load_or_extract_mert_features_cached(
                    str(audio),
                    cache_dir=cache_dir,
                    layers=(6,),
                )
                self.assertEqual(mock_extract.call_count, 2)

                # Modified audio bytes miss cache even at the same path.
                audio.write_bytes(b"audio-bytes-v2-edited")
                ssl_features.load_or_extract_mert_features_cached(
                    str(audio),
                    cache_dir=cache_dir,
                    layers=(2, 6, 10, 16),
                )
                self.assertEqual(mock_extract.call_count, 3)

                # Corrupt cache file falls back cleanly and rewrites valid float32.
                v2_cache = ssl_features.mert_hash_cache_path(
                    audio, cache_dir=cache_dir, layers=(2, 6, 10, 16)
                )
                v2_cache.write_bytes(b"not-a-valid-npy")
                recovered = ssl_features.load_or_extract_mert_features_cached(
                    str(audio),
                    cache_dir=cache_dir,
                    layers=(2, 6, 10, 16),
                )
                self.assertEqual(mock_extract.call_count, 4)
                np.testing.assert_allclose(recovered, expected)
                self.assertEqual(np.load(v2_cache).dtype, np.float32)

    def test_pretrained_mert_cache_dir_env_override_and_clear(self):
        from stepcovnet.core import pretrained

        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch.dict(os.environ, {"STEPCOVNET_MERT_CACHE_DIR": "off"}):
                self.assertIsNone(pretrained.get_default_mert_cache_dir())

            with mock.patch.dict(os.environ, {"STEPCOVNET_MERT_CACHE_DIR": tmpdir}):
                resolved = pretrained.get_default_mert_cache_dir()
                self.assertEqual(resolved, pathlib.Path(tmpdir))
                cached_file = pathlib.Path(tmpdir) / "abc_def.mert.npy"
                np.save(cached_file, np.zeros((4, 2), dtype=np.float32))
                removed = pretrained.clear_mert_cache()
                self.assertEqual(removed, 1)
                self.assertFalse(cached_file.exists())


class OmarRqAndMuQBackbonesTest(unittest.TestCase):
    def test_infer_ssl_backbone_from_suffix(self):
        self.assertEqual(
            ssl_features.infer_ssl_backbone_from_suffix(".omar_rq.npy"),
            ssl_features.SSL_BACKBONE_OMAR_RQ,
        )
        self.assertEqual(
            ssl_features.infer_ssl_backbone_from_suffix(".muq.npy"),
            ssl_features.SSL_BACKBONE_MUQ,
        )
        self.assertEqual(
            ssl_features.infer_ssl_backbone_from_suffix(".mert_l2_6_10_16.npy"),
            ssl_features.SSL_BACKBONE_MERT,
        )

    def test_extract_omar_rq_and_muq_features_with_mocks(self):
        import torch  # noqa: PLC0415

        fake_wave = np.random.randn(48000).astype(np.float32)

        class _FakeOmarModel:
            sr = 24000

            def extract_embeddings(self, x, layers):
                return torch.ones(
                    (len(layers), int(x.shape[0]), 25, 16), dtype=torch.float32
                )

        class _FakeMuQModel:
            def __call__(self, x, output_hidden_states=True):
                assert output_hidden_states
                states = tuple(
                    torch.full(
                        (int(x.shape[0]), 25, 16), float(idx + 1), dtype=torch.float32
                    )
                    for idx in range(13)
                )
                return types.SimpleNamespace(hidden_states=states)

        with (
            mock.patch.object(
                librosa, "load", return_value=(fake_wave, 24000), autospec=True
            ),
            mock.patch.object(
                mel_onset, "onset_frame_count", return_value=200, autospec=True
            ),
        ):
            omar_out = ssl_features.extract_omar_rq_features_from_audio(
                "/fake/track.ogg",
                model=_FakeOmarModel(),
                device="cpu",
            )
            muq_out = ssl_features.extract_muq_features_from_audio(
                "/fake/track.ogg",
                model=_FakeMuQModel(),
                device="cpu",
            )
        self.assertEqual(omar_out.shape, (200, 16))
        self.assertEqual(omar_out.dtype, np.float32)
        self.assertEqual(muq_out.shape, (200, 16))
        self.assertEqual(muq_out.dtype, np.float32)

    def test_load_or_extract_ssl_features_cached_dispatch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            audio = pathlib.Path(tmpdir) / "song.ogg"
            audio.write_bytes(b"abc")
            omar_arr = np.full((10, 4), 2.0, dtype=np.float32)
            muq_arr = np.full((10, 4), 3.0, dtype=np.float32)
            mert_arr = np.full((10, 4), 1.0, dtype=np.float32)
            with (
                mock.patch.object(
                    ssl_features,
                    "load_or_extract_omar_rq_features_cached",
                    return_value=omar_arr,
                    autospec=True,
                ) as mock_omar,
                mock.patch.object(
                    ssl_features,
                    "load_or_extract_muq_features_cached",
                    return_value=muq_arr,
                    autospec=True,
                ) as mock_muq,
                mock.patch.object(
                    ssl_features,
                    "load_or_extract_mert_features_cached",
                    return_value=mert_arr,
                    autospec=True,
                ) as mock_mert,
            ):
                np.testing.assert_allclose(
                    ssl_features.load_or_extract_ssl_features_cached(
                        str(audio), cache_suffix=".omar_rq.npy"
                    ),
                    omar_arr,
                )
                np.testing.assert_allclose(
                    ssl_features.load_or_extract_ssl_features_cached(
                        str(audio), cache_suffix=".muq.npy"
                    ),
                    muq_arr,
                )
                np.testing.assert_allclose(
                    ssl_features.load_or_extract_ssl_features_cached(
                        str(audio), cache_suffix=".mert_l2_6_10_16.npy"
                    ),
                    mert_arr,
                )
            self.assertEqual(mock_omar.call_count, 1)
            self.assertEqual(mock_muq.call_count, 1)
            self.assertEqual(mock_mert.call_count, 1)


@contextlib.contextmanager
def _patch_sys_modules(overrides: dict[str, object]):
    """Patch only the given ``sys.modules`` keys without evicting lazy C++ imports."""
    sentinel = object()
    previous = {k: sys.modules.get(k, sentinel) for k in overrides}
    try:
        sys.modules.update(overrides)  # type: ignore[arg-type]
        yield
    finally:
        for k, prev in previous.items():
            if prev is sentinel:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev  # type: ignore[assignment]


class SslModelCacheBehaviorTest(unittest.TestCase):
    def setUp(self) -> None:
        ssl_features.clear_ssl_model_cache(intentional=True)

    def tearDown(self) -> None:
        ssl_features.clear_ssl_model_cache(intentional=True)

    def test_second_cold_song_reuses_mert_muq_and_omar_without_reloading(self) -> None:
        import torch  # noqa: PLC0415

        class _DummyModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.sr = 24000
                self.w = torch.nn.Parameter(torch.ones(2, 2))

            def extract_embeddings(self, x, layers):
                return torch.ones(
                    (len(layers), int(x.shape[0]), 25, 16), dtype=torch.float32
                )

            def forward(self, x, output_hidden_states=True):
                states = tuple(
                    torch.full(
                        (int(x.shape[0]), 25, 16), float(idx + 1), dtype=torch.float32
                    )
                    for idx in range(13)
                )
                return types.SimpleNamespace(hidden_states=states)

        def _fake_from_pretrained(
            pretrained_model_name_or_path: str,
            *,
            trust_remote_code: bool = False,
            revision: str | None = None,
        ) -> object:
            del pretrained_model_name_or_path, trust_remote_code, revision

        def _fake_muq_from_pretrained(pretrained_model_name_or_path: str) -> object:
            del pretrained_model_name_or_path

        def _fake_get_model(*, model_id: str, device: str) -> object:
            del model_id, device

        fake_wave = np.random.randn(24000).astype(np.float32)
        fake_hidden = np.ones((10, constants.MERT_HIDDEN_SIZE), dtype=np.float32)
        mert_from_pretrained = mock.create_autospec(
            _fake_from_pretrained, side_effect=lambda *a, **kw: _DummyModule()
        )
        proc_from_pretrained = mock.create_autospec(
            _fake_from_pretrained, side_effect=lambda *a, **kw: types.SimpleNamespace()
        )
        muq_from_pretrained = mock.create_autospec(
            _fake_muq_from_pretrained, side_effect=lambda *a, **kw: _DummyModule()
        )
        omar_get_model = mock.create_autospec(
            _fake_get_model, side_effect=lambda *a, **kw: _DummyModule()
        )

        fake_transformers = types.SimpleNamespace(
            Wav2Vec2FeatureExtractor=types.SimpleNamespace(
                from_pretrained=proc_from_pretrained
            ),
            AutoModel=types.SimpleNamespace(from_pretrained=mert_from_pretrained),
        )
        fake_muq = types.SimpleNamespace(
            MuQ=types.SimpleNamespace(from_pretrained=muq_from_pretrained)
        )
        fake_omar = types.SimpleNamespace(get_model=omar_get_model)

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            _patch_sys_modules({"muq": fake_muq, "omar_rq": fake_omar}),
            mock.patch.object(
                ssl_features,
                "_require_ssl_deps",
                return_value=(torch, fake_transformers),
                autospec=True,
            ),
            mock.patch.object(
                librosa, "load", return_value=(fake_wave, 24000), autospec=True
            ),
            mock.patch.object(
                mel_onset, "onset_frame_count", return_value=100, autospec=True
            ),
            mock.patch.object(
                ssl_features,
                "_mert_hidden_states_for_chunk",
                return_value=fake_hidden,
                autospec=True,
            ),
        ):
            tmp = pathlib.Path(tmpdir)
            cache_dir = tmp / "ssl_cache"
            song1 = tmp / "song1.ogg"
            song2 = tmp / "song2.ogg"
            song1.write_bytes(b"cold-song-1")
            song2.write_bytes(b"cold-song-2")

            # Two distinct uncached songs -> each backbone loads from disk ONCE.
            ssl_features.load_or_extract_mert_features_cached(
                str(song1), cache_dir=cache_dir, model_name="mert-x", device="cpu"
            )
            ssl_features.load_or_extract_mert_features_cached(
                str(song2), cache_dir=cache_dir, model_name="mert-x", device="cpu"
            )
            ssl_features.load_or_extract_muq_features_cached(
                str(song1), cache_dir=cache_dir, model_name="muq-x", device="cpu"
            )
            ssl_features.load_or_extract_muq_features_cached(
                str(song2), cache_dir=cache_dir, model_name="muq-x", device="cpu"
            )
            ssl_features.load_or_extract_omar_rq_features_cached(
                str(song1), cache_dir=cache_dir, model_name="omar-x", device="cpu"
            )
            ssl_features.load_or_extract_omar_rq_features_cached(
                str(song2), cache_dir=cache_dir, model_name="omar-x", device="cpu"
            )

        self.assertEqual(mert_from_pretrained.call_count, 1)
        self.assertEqual(proc_from_pretrained.call_count, 1)
        self.assertEqual(muq_from_pretrained.call_count, 1)
        self.assertEqual(omar_get_model.call_count, 1)
        self.assertEqual(ssl_features.get_ssl_model_cache_stats()["cached_models"], 3)

        # Default MERT model pins DEFAULT_MERT_REVISION and suppresses Windows symlink warning.
        ssl_features.clear_ssl_model_cache(intentional=True)
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(
                ssl_features,
                "require_ssl_deps",
                return_value=(torch, fake_transformers),
                autospec=True,
            ),
        ):
            os.environ.pop("HF_HUB_DISABLE_SYMLINKS_WARNING", None)
            ssl_features.load_mert_model(ssl_features.DEFAULT_MERT_MODEL, "cpu")
            self.assertEqual(os.environ.get("HF_HUB_DISABLE_SYMLINKS_WARNING"), "1")
        self.assertEqual(
            mert_from_pretrained.call_args.kwargs.get("revision"),
            ssl_features.DEFAULT_MERT_REVISION,
        )
        self.assertEqual(
            proc_from_pretrained.call_args.kwargs.get("revision"),
            ssl_features.DEFAULT_MERT_REVISION,
        )

    def test_release_cached_ssl_models_frees_gpu_memory_and_warns_on_unintentional_reload(
        self,
    ) -> None:
        import torch  # noqa: PLC0415

        class _FakeCudaModule:
            def __init__(self) -> None:
                self.moves: list[str] = []

            def eval(self) -> "_FakeCudaModule":
                return self

            def to(self, dev: str) -> "_FakeCudaModule":
                self.moves.append(dev)
                return self

        created_refs: list[weakref.ref] = []

        def _make_muq(*_a, **_kw) -> _FakeCudaModule:
            m = _FakeCudaModule()
            created_refs.append(weakref.ref(m))
            return m

        def _fake_muq_from_pretrained(pretrained_model_name_or_path: str) -> object:
            del pretrained_model_name_or_path

        fake_muq = types.SimpleNamespace(
            MuQ=types.SimpleNamespace(
                from_pretrained=mock.create_autospec(
                    _fake_muq_from_pretrained, side_effect=_make_muq
                )
            )
        )
        with (
            _patch_sys_modules({"muq": fake_muq}),
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(
                torch.cuda, "empty_cache", autospec=True
            ) as mock_empty_cache,
        ):
            ssl_features.load_muq_model("muq-vram-test", "cuda")
            self.assertEqual(
                ssl_features.get_ssl_model_cache_stats()["cached_models"], 1
            )
            cleared = ssl_features.release_cached_ssl_models(intentional=True)
            self.assertEqual(cleared, 1)
            self.assertEqual(
                ssl_features.get_ssl_model_cache_stats()["cached_models"], 0
            )
            self.assertIsNone(created_refs[0]())
            self.assertGreaterEqual(mock_empty_cache.call_count, 1)

            # Intentional release reset the counter -> next load emits no warning.
            buf_ok = io.StringIO()
            with contextlib.redirect_stdout(buf_ok):
                ssl_features.load_muq_model("muq-vram-test", "cuda")
            self.assertEqual(buf_ok.getvalue(), "")

            # Unintentional clear -> reload emits [PERF WARNING].
            ssl_features.clear_ssl_model_cache(intentional=False)
            buf_warn = io.StringIO()
            with contextlib.redirect_stdout(buf_warn):
                ssl_features.load_muq_model("muq-vram-test", "cuda")
            self.assertIn("[PERF WARNING]", buf_warn.getvalue())
            self.assertIn("muq-vram-test", buf_warn.getvalue())
            self.assertIn("2x", buf_warn.getvalue())
