from __future__ import annotations

import pathlib
import sys
import tempfile
import types
import unittest
from unittest import mock

import librosa
import numpy as np

from stepcovnet.core import constants, mel_onset
from stepcovnet.ssl import cache as ssl_cache
from stepcovnet.ssl import features as ssl_features
from stepcovnet.ssl import mert as ssl_mert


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
        with self.assertRaises(ValueError):
            ssl_mert.stack_mert_layers([])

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

    def test_require_ssl_deps_returns_modules(self) -> None:
        fake_torch = types.ModuleType("torch")
        fake_transformers = types.ModuleType("transformers")
        sentinel = object()
        saved = {
            name: sys.modules.get(name, sentinel) for name in ("torch", "transformers")
        }
        sys.modules["torch"] = fake_torch
        sys.modules["transformers"] = fake_transformers
        try:
            torch_mod, tf_mod = ssl_mert.require_ssl_deps()
        finally:
            for name, prev in saved.items():
                if prev is sentinel:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = prev  # type: ignore[assignment]
        self.assertIs(torch_mod, fake_torch)
        self.assertIs(tf_mod, fake_transformers)

        # Missing transformers raises the actionable ImportError.
        sys.modules["torch"] = fake_torch
        sys.modules["transformers"] = None  # type: ignore[assignment]
        try:
            with self.assertRaisesRegex(ImportError, "MERT extraction requires"):
                ssl_mert.require_ssl_deps()
        finally:
            for name, prev in saved.items():
                if prev is sentinel:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = prev  # type: ignore[assignment]

    def test_ssl_modules_avoid_static_transformers_imports_for_pyright(self) -> None:
        """Keep Pyright from binding ~2,600 site-packages/transformers modules."""
        import ast

        repo_root = pathlib.Path(__file__).resolve().parents[2]
        for rel in (
            "src/stepcovnet/ssl/mert.py",
            "src/stepcovnet/ssl/extract_cli.py",
        ):
            tree = ast.parse((repo_root / rel).read_text(encoding="utf-8"))
            static_tf_imports = [
                node
                for node in ast.walk(tree)
                if (
                    isinstance(node, ast.Import)
                    and any(
                        a.name == "transformers" or a.name.startswith("transformers.")
                        for a in node.names
                    )
                )
                or (
                    isinstance(node, ast.ImportFrom)
                    and node.module is not None
                    and (
                        node.module == "transformers"
                        or node.module.startswith("transformers.")
                    )
                )
            ]
            self.assertEqual(
                static_tf_imports,
                [],
                f"{rel} must load transformers dynamically via importlib.import_module",
            )

    def test_mert_hidden_states_for_chunk_full_paths(self) -> None:
        import torch

        class _FakeBatch(dict):
            def __init__(self, input_values: torch.Tensor, mask: torch.Tensor | None):
                super().__init__()
                self.input_values = input_values
                if mask is not None:
                    self["attention_mask"] = mask

        class _FakeProcessor:
            def __init__(self, with_mask: bool) -> None:
                self.with_mask = with_mask

            def __call__(self, waveform, sampling_rate, return_tensors, padding):
                del sampling_rate, return_tensors, padding
                values = torch.from_numpy(waveform).unsqueeze(0)
                mask = torch.ones_like(values) if self.with_mask else None
                return _FakeBatch(values, mask)

        class _FakeModel:
            def __init__(self) -> None:
                self.seen_mask = False

            def __call__(
                self,
                input_values,
                attention_mask=None,
                output_hidden_states=True,
                return_dict=True,
            ):
                assert output_hidden_states
                assert return_dict
                self.seen_mask = attention_mask is not None
                t_steps = 4
                states = tuple(
                    torch.full(
                        (int(input_values.shape[0]), t_steps, 3),
                        float(i + 1),
                        dtype=torch.float32,
                    )
                    for i in range(3)
                )
                return types.SimpleNamespace(hidden_states=states)

        model = _FakeModel()
        wave = np.ones(16, dtype=np.float32)

        with mock.patch.object(
            ssl_features,
            "require_ssl_deps",
            return_value=(torch, types.ModuleType("transformers")),
            autospec=True,
        ):
            with self.assertRaises(ValueError):
                ssl_mert.mert_hidden_states_for_chunk(
                    wave,
                    model=model,
                    processor=_FakeProcessor(False),
                    layer=0,
                    layers=(),
                    device="cpu",
                )

            empty_stacked = ssl_mert.mert_hidden_states_for_chunk(
                np.array([], dtype=np.float32),
                model=model,
                processor=_FakeProcessor(False),
                layer=0,
                layers=(0, 1),
                stack_layers=True,
                device="cpu",
            )
            self.assertEqual(empty_stacked.shape, (0, 2, constants.MERT_HIDDEN_SIZE))

            out_mask = ssl_mert.mert_hidden_states_for_chunk(
                wave,
                model=model,
                processor=_FakeProcessor(True),
                layer=0,
                layers=(0, 2),
                stack_layers=True,
                device="cpu",
            )
            self.assertTrue(model.seen_mask)
            self.assertEqual(out_mask.shape, (4, 2, 3))

            out_nomask = ssl_mert.mert_hidden_states_for_chunk(
                wave,
                model=model,
                processor=_FakeProcessor(False),
                layer=1,
                stack_layers=False,
                device="cpu",
            )
            self.assertFalse(model.seen_mask)
            self.assertEqual(out_nomask.shape, (4, 3))

            with self.assertRaises(ValueError):
                ssl_mert.mert_hidden_states_for_chunk(
                    wave,
                    model=model,
                    processor=_FakeProcessor(False),
                    layer=10,
                    device="cpu",
                )

    def test_extract_save_and_cache_edge_cases(self) -> None:
        fake_stacked = np.ones((4, 2, 3), dtype=np.float32)
        silent = np.zeros(2400, dtype=np.float32)
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            mock.patch.object(
                librosa, "load", return_value=(silent, 24000), autospec=True
            ),
            mock.patch.object(
                mel_onset, "onset_frame_count", return_value=6, autospec=True
            ),
            mock.patch.object(
                ssl_features,
                "mert_hidden_states_for_chunk",
                return_value=fake_stacked,
                autospec=True,
            ),
        ):
            out = ssl_mert.extract_mert_features_from_audio(
                "/fake/silent.wav",
                layers=(0, 1),
                stack_layers=True,
                model=types.SimpleNamespace(),
                processor=types.SimpleNamespace(),
                align_endpoint=True,
            )
            self.assertEqual(out.shape, (6, 2, 3))

            saved_path = str(pathlib.Path(tmpdir) / "saved.npy")
            ssl_mert.extract_and_save_mert_features(
                "/fake/silent.wav",
                saved_path,
                layers=(0, 1),
                stack_layers=True,
                model=types.SimpleNamespace(),
                processor=types.SimpleNamespace(),
                align_endpoint=True,
            )
            self.assertEqual(np.load(saved_path).shape, (6, 2, 3))

            audio = pathlib.Path(tmpdir) / "song.wav"
            audio.write_bytes(b"mert-edge")
            bypassed = ssl_mert.load_or_extract_mert_features_cached(
                str(audio),
                cache_dir=None,
                layers=(0, 1),
                stack_layers=True,
                model=types.SimpleNamespace(),
                processor=types.SimpleNamespace(),
                align_endpoint=True,
            )
            self.assertEqual(bypassed.shape, (6, 2, 3))

            cache_path = ssl_cache.mert_hash_cache_path(
                audio,
                cache_dir=tmpdir,
                layers=(0, 1),
                stack_layers=True,
                align_endpoint=True,
            )
            np.save(cache_path, np.ones((4, 3), dtype=np.float32))
            recovered = ssl_mert.load_or_extract_mert_features_cached(
                str(audio),
                cache_dir=tmpdir,
                layers=(0, 1),
                stack_layers=True,
                model=types.SimpleNamespace(),
                processor=types.SimpleNamespace(),
                align_endpoint=True,
            )
            self.assertEqual(recovered.shape, (6, 2, 3))
