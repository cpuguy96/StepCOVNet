from __future__ import annotations

import importlib
import importlib.util
import os
import pathlib
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from tools.ci import warm_numba_cache


class WarmNumbaCacheTest(unittest.TestCase):
    def test_normalize_package_mtimes_and_populated_cache_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            missing = root / "missing"
            self.assertEqual(warm_numba_cache.normalize_package_mtimes(missing), 0)
            self.assertFalse(warm_numba_cache.has_populated_numba_cache(missing))

            pkg = root / "pkg"
            (pkg / "sub").mkdir(parents=True)
            py_a = pkg / "a.py"
            py_b = pkg / "sub" / "b.py"
            py_a.write_text("x = 1\n", encoding="utf-8")
            py_b.write_text("y = 2\n", encoding="utf-8")
            # Directory ending with .py is ignored cleanly.
            (pkg / "dir.py").mkdir()

            changed = warm_numba_cache.normalize_package_mtimes(pkg)
            self.assertEqual(changed, 2)
            self.assertEqual(
                int(py_a.stat().st_mtime), warm_numba_cache.FIXED_LIBROSA_MTIME
            )
            self.assertEqual(
                int(py_b.stat().st_mtime), warm_numba_cache.FIXED_LIBROSA_MTIME
            )
            # Second pass is an idempotent no-op.
            self.assertEqual(warm_numba_cache.normalize_package_mtimes(pkg), 0)

            cache_dir = root / "cache"
            cache_dir.mkdir()
            self.assertFalse(warm_numba_cache.has_populated_numba_cache(cache_dir))
            (cache_dir / "k.nbi").write_bytes(b"idx")
            self.assertFalse(warm_numba_cache.has_populated_numba_cache(cache_dir))
            (cache_dir / "k.nbc").write_bytes(b"data")
            self.assertTrue(warm_numba_cache.has_populated_numba_cache(cache_dir))

    def test_resolve_librosa_package_dir_handles_present_and_missing_spec(self) -> None:
        with mock.patch.object(
            importlib.util, "find_spec", return_value=None, autospec=True
        ):
            self.assertIsNone(warm_numba_cache._resolve_librosa_package_dir())

        fake_spec = types.SimpleNamespace(submodule_search_locations=["/opt/librosa"])
        with mock.patch.object(
            importlib.util, "find_spec", return_value=fake_spec, autospec=True
        ):
            self.assertEqual(
                warm_numba_cache._resolve_librosa_package_dir(),
                pathlib.Path("/opt/librosa"),
            )

    def test_warm_kernels_hit_miss_and_cli_main(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pkg = root / "fake_librosa"
            pkg.mkdir()
            py_file = pkg / "__init__.py"
            py_file.write_text("# stub\n", encoding="utf-8")
            cache_dir = root / "numba_seed"

            calls: list[str] = []
            fake_librosa = types.SimpleNamespace(
                feature=types.SimpleNamespace(
                    melspectrogram=lambda **_kw: calls.append("mel")
                ),
                onset=types.SimpleNamespace(
                    onset_strength=lambda **_kw: (
                        calls.append("onset_strength") or np.zeros(8, dtype=np.float32)
                    ),
                    onset_detect=lambda **_kw: calls.append("onset_detect"),
                ),
                beat=types.SimpleNamespace(
                    beat_track=lambda **_kw: calls.append("beat_track")
                ),
                effects=types.SimpleNamespace(
                    time_stretch=lambda _y, **_kw: calls.append("time_stretch"),
                    pitch_shift=lambda _y, **_kw: calls.append("pitch_shift"),
                ),
                decompose=types.SimpleNamespace(hpss=lambda _s: calls.append("hpss")),
                stft=lambda _y: np.zeros((4, 4), dtype=np.complex64),
            )

            real_import = importlib.import_module

            def _fake_import(name: str, package: str | None = None):
                if name == "librosa":
                    return fake_librosa
                return real_import(name, package)

            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch.object(
                    importlib, "import_module", side_effect=_fake_import, autospec=True
                ),
            ):
                warmed = warm_numba_cache.warm_librosa_numba_kernels(
                    cache_dir, librosa_dir=pkg
                )
                self.assertTrue(warmed)
                self.assertEqual(os.environ["NUMBA_CACHE_DIR"], str(cache_dir))
                self.assertEqual(os.environ["NUMBA_CPU_NAME"], "generic")
                self.assertEqual(os.environ["NUMBA_CPU_FEATURES"], "")
                self.assertEqual(
                    calls,
                    [
                        "mel",
                        "onset_strength",
                        "beat_track",
                        "onset_detect",
                        "time_stretch",
                        "pitch_shift",
                        "hpss",
                    ],
                )
                self.assertEqual(
                    int(py_file.stat().st_mtime), warm_numba_cache.FIXED_LIBROSA_MTIME
                )

            # Once cache has .nbi/.nbc, warmup returns False without re-importing librosa.
            (cache_dir / "fn.nbi").write_bytes(b"i")
            (cache_dir / "fn.nbc").write_bytes(b"c")
            with (
                mock.patch.object(
                    importlib.util, "find_spec", return_value=None, autospec=True
                ),
                mock.patch.object(
                    importlib,
                    "import_module",
                    side_effect=AssertionError("should not import on cache hit"),
                    autospec=True,
                ),
            ):
                self.assertEqual(
                    warm_numba_cache.main(["--cache-dir", str(cache_dir)]), 0
                )

            # --force bypasses the cache-hit shortcut.
            calls.clear()
            fake_pkg_spec = types.SimpleNamespace(submodule_search_locations=[str(pkg)])
            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(
                    importlib.util,
                    "find_spec",
                    return_value=fake_pkg_spec,
                    autospec=True,
                ),
                mock.patch.object(
                    importlib, "import_module", side_effect=_fake_import, autospec=True
                ),
            ):
                self.assertEqual(
                    warm_numba_cache.main(["--cache-dir", str(cache_dir), "--force"]), 0
                )
            self.assertEqual(len(calls), 7)


if __name__ == "__main__":
    unittest.main()
