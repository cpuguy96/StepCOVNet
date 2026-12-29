import os
import pathlib
import tempfile
import unittest
import zipfile
from unittest import mock

from stepcovnet.core import pretrained


class GetDefaultModelsDirTest(unittest.TestCase):
    """Tests for get_default_models_dir."""

    def test_returns_path_under_home_or_localappdata(self):
        """get_default_models_dir returns a Path ending with models; no crash."""
        path = pretrained.get_default_models_dir()
        self.assertIsInstance(path, pathlib.Path)
        self.assertEqual(path.name, "models")
        # Posix uses .stepcovnet, Windows uses stepcovnet under LOCALAPPDATA/home
        self.assertTrue(
            any("stepcovnet" in p for p in path.parts),
            msg=f"path.parts={path.parts}",
        )

    def test_on_posix_uses_home(self):
        """When os.name is not nt, path is under Path.home() / .stepcovnet."""
        fake_home = pathlib.Path(tempfile.gettempdir()) / "fake_home"
        with (
            mock.patch.object(os, "name", "posix"),
            mock.patch.object(
                pathlib.Path, "home", return_value=fake_home, autospec=True
            ),
        ):
            path = pretrained.get_default_models_dir()
        self.assertEqual(path.name, "models")
        self.assertIn(".stepcovnet", path.parts)
        self.assertEqual(path, fake_home / ".stepcovnet" / "models")

    def test_on_windows_uses_localappdata_when_set(self):
        """On Windows, when LOCALAPPDATA is set, path is under it."""
        if os.name != "nt":
            self.skipTest("Windows only")
        with mock.patch.dict(
            os.environ, {"LOCALAPPDATA": "C:\\CustomAppData"}, clear=False
        ):
            path = pretrained.get_default_models_dir()
        self.assertTrue(path.parts[0].startswith("C"), path.parts)
        self.assertIn("CustomAppData", path.parts)
        self.assertIn("stepcovnet", path.parts)
        self.assertEqual(path.name, "models")

    def test_on_windows_falls_back_to_home_when_localappdata_unset(self):
        """On Windows, when LOCALAPPDATA is unset or empty, path uses Path.home()."""
        if os.name != "nt":
            self.skipTest("Windows only")
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": ""}, clear=False):
            path = pretrained.get_default_models_dir()
        self.assertIn("stepcovnet", path.parts)
        self.assertEqual(path.name, "models")


class ExtractDriveFileIdTest(unittest.TestCase):
    """Tests for _extract_drive_file_id."""

    def test_full_share_url_returns_id(self):
        """Full share URL returns the file ID."""
        url = "https://drive.google.com/file/d/1abcXYZ123/view?usp=sharing"
        self.assertEqual(pretrained._extract_drive_file_id(url), "1abcXYZ123")

    def test_uc_id_query_returns_id(self):
        """URL with uc?id= returns the ID."""
        url = "https://drive.google.com/uc?id=1abcXYZ123"
        self.assertEqual(pretrained._extract_drive_file_id(url), "1abcXYZ123")

    def test_plain_id_returns_same(self):
        """Plain file ID is returned as-is."""
        self.assertEqual(pretrained._extract_drive_file_id("1abcXYZ123"), "1abcXYZ123")

    def test_empty_string_returns_empty(self):
        """Empty string returns empty."""
        self.assertEqual(pretrained._extract_drive_file_id(""), "")
        self.assertEqual(pretrained._extract_drive_file_id("   "), "")

    def test_none_returns_empty(self):
        """None is treated as empty."""
        self.assertEqual(pretrained._extract_drive_file_id(None), "")

    def test_malformed_url_returns_as_is(self):
        """URL with no /file/d/ or id= returns input as-is."""
        self.assertEqual(
            pretrained._extract_drive_file_id("https://example.com/other"),
            "https://example.com/other",
        )


class DownloadZipAndExtractCheckpointTest(unittest.TestCase):
    """Tests for _download_zip_and_extract_checkpoint."""

    def test_zip_with_no_checkpoint_raises_runtimeerror(self):
        """When the zip contains no .pt file, raises RuntimeError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = pathlib.Path(tmpdir) / "out.pt"
            with mock.patch.object(
                pretrained.gdown, "download", autospec=True
            ) as mock_download:

                def create_zip_without_checkpoint(url, output, **kwargs):
                    with zipfile.ZipFile(output, "w") as zf:
                        zf.writestr("readme.txt", b"no model here")

                mock_download.side_effect = create_zip_without_checkpoint
                with self.assertRaises(RuntimeError) as ctx:
                    pretrained._download_zip_and_extract_checkpoint("id", out_path)
                self.assertIn("contains no .pt file", str(ctx.exception))
                self.assertIn("readme.txt", str(ctx.exception))


class ResolveOnsetModelPathTest(unittest.TestCase):
    """Tests for resolve_onset_model_path."""

    def test_provided_path_exists_returns_it(self):
        """When provided_path exists, returns that path."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = pathlib.Path(tmpdir) / "onset.pt"
            with pathlib.Path(path).open("w") as f:
                f.write("")
            result = pretrained.resolve_onset_model_path(path)
            self.assertEqual(result, str(pathlib.Path(path).resolve()))

    def test_provided_path_missing_raises_filenotfounderror(self):
        """When provided_path is set but file does not exist, raises FileNotFoundError."""
        with self.assertRaises(FileNotFoundError) as ctx:
            pretrained.resolve_onset_model_path("/nonexistent/onset.pt")
        self.assertIn("Onset model path does not exist", str(ctx.exception))

    def test_none_and_file_in_default_dir_returns_cached_path(self):
        """When provided_path is None and file exists in default dir, returns that path (no download)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cached = pathlib.Path(tmpdir) / pretrained._ONSET_FILENAME
            with cached.open("w") as f:
                f.write("")
            with mock.patch.object(
                pretrained,
                "get_default_models_dir",
                return_value=pathlib.Path(tmpdir),
                autospec=True,
            ):
                result = pretrained.resolve_onset_model_path(None)
        self.assertEqual(result, str(cached))

    def test_none_and_empty_drive_id_raises_valueerror(self):
        """When provided_path is None and DEFAULT_ONSET_DRIVE_ID is empty, raises ValueError."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            mock.patch.object(
                pretrained,
                "get_default_models_dir",
                return_value=pathlib.Path(tmpdir),
                autospec=True,
            ),
            mock.patch.object(pretrained, "DEFAULT_ONSET_DRIVE_ID", ""),
            self.assertRaises(ValueError) as ctx,
        ):
            pretrained.resolve_onset_model_path(None)
        self.assertIn("DEFAULT_ONSET_DRIVE_ID", str(ctx.exception))
        self.assertIn("--onset_model_path", str(ctx.exception))

    def test_none_and_drive_id_set_downloads_zip_and_returns_path(self):
        """When provided_path is None, no cached file, and Drive ID set, downloads zip and extracts .pt."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                mock.patch.object(
                    pretrained,
                    "get_default_models_dir",
                    return_value=pathlib.Path(tmpdir),
                    autospec=True,
                ),
                mock.patch.object(
                    pretrained,
                    "DEFAULT_ONSET_DRIVE_ID",
                    "test_drive_id_123",
                ),
                mock.patch.object(
                    pretrained.gdown, "download", autospec=True
                ) as mock_download,
            ):
                out_path = pathlib.Path(tmpdir) / pretrained._ONSET_FILENAME

                def create_zip_with_checkpoint(url, output, **kwargs):
                    with zipfile.ZipFile(output, "w") as zf:
                        zf.writestr("model.pt", b"dummy")

                mock_download.side_effect = create_zip_with_checkpoint
                result = pretrained.resolve_onset_model_path(None)
            self.assertEqual(result, str(out_path))
            self.assertTrue(pathlib.Path(out_path).is_file())
            mock_download.assert_called_once()
            call_args = mock_download.call_args[0]
            self.assertIn("test_drive_id_123", call_args[0])
            self.assertTrue(call_args[1].endswith("_download.zip"))

    def test_empty_string_treated_as_none(self):
        """Empty or whitespace provided_path is treated as None (use default/cache/download)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cached = pathlib.Path(tmpdir) / pretrained._ONSET_FILENAME
            with cached.open("w") as f:
                f.write("")
            with mock.patch.object(
                pretrained,
                "get_default_models_dir",
                return_value=pathlib.Path(tmpdir),
                autospec=True,
            ):
                for empty in ("", "  ", "\t"):
                    result = pretrained.resolve_onset_model_path(empty)
                    self.assertEqual(result, str(cached))

    def test_legacy_cached_onset_does_not_skip_versioned_download(self):
        """Stale legacy onset.pt in cache does not satisfy versioned resolution."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = pathlib.Path(tmpdir)
            (cache_dir / "onset.pt").write_text("stale")
            with (
                mock.patch.object(
                    pretrained,
                    "get_default_models_dir",
                    return_value=cache_dir,
                    autospec=True,
                ),
                mock.patch.object(
                    pretrained,
                    "DEFAULT_ONSET_DRIVE_ID",
                    "test_drive_id_123",
                ),
                mock.patch.object(
                    pretrained.gdown, "download", autospec=True
                ) as mock_download,
            ):

                def create_zip_with_checkpoint(url, output, **kwargs):
                    with zipfile.ZipFile(output, "w") as zf:
                        zf.writestr("model.pt", b"fresh_onset")

                mock_download.side_effect = create_zip_with_checkpoint
                result = pretrained.resolve_onset_model_path(None)
            expected = cache_dir / pretrained._ONSET_FILENAME
            self.assertEqual(result, str(expected))
            self.assertEqual(expected.read_bytes(), b"fresh_onset")
            mock_download.assert_called_once()

    def test_download_fails_to_create_zip_raises_runtimeerror(self):
        """When Drive ID is set but gdown does not create the zip, raises RuntimeError."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            mock.patch.object(
                pretrained,
                "get_default_models_dir",
                return_value=pathlib.Path(tmpdir),
                autospec=True,
            ),
            mock.patch.object(pretrained, "DEFAULT_ONSET_DRIVE_ID", "id123"),
            mock.patch.object(
                pretrained.gdown, "download", autospec=True
            ),  # no side_effect
        ):
            with self.assertRaises(RuntimeError) as ctx:
                pretrained.resolve_onset_model_path(None)
            self.assertIn(
                "Download from Drive did not produce file",
                str(ctx.exception),
            )


class ResolveArrowModelPathTest(unittest.TestCase):
    """Tests for resolve_arrow_model_path."""

    def test_provided_path_exists_returns_it(self):
        """When provided_path exists, returns that path."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = pathlib.Path(tmpdir) / "arrow.pt"
            with pathlib.Path(path).open("w") as f:
                f.write("")
            result = pretrained.resolve_arrow_model_path(path)
            self.assertEqual(result, str(pathlib.Path(path).resolve()))

    def test_provided_path_missing_raises_filenotfounderror(self):
        """When provided_path is set but file does not exist, raises FileNotFoundError."""
        with self.assertRaises(FileNotFoundError) as ctx:
            pretrained.resolve_arrow_model_path("/nonexistent/arrow.pt")
        self.assertIn("Arrow model path does not exist", str(ctx.exception))

    def test_none_and_file_in_default_dir_returns_cached_path(self):
        """When provided_path is None and file exists in default dir, returns that path."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cached = pathlib.Path(tmpdir) / pretrained._ARROW_FILENAME
            with cached.open("w") as f:
                f.write("")
            with mock.patch.object(
                pretrained,
                "get_default_models_dir",
                return_value=pathlib.Path(tmpdir),
                autospec=True,
            ):
                result = pretrained.resolve_arrow_model_path(None)
        self.assertEqual(result, str(cached))

    def test_none_and_empty_drive_id_raises_valueerror(self):
        """When provided_path is None and DEFAULT_ARROW_DRIVE_ID is empty, raises ValueError."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            mock.patch.object(
                pretrained,
                "get_default_models_dir",
                return_value=pathlib.Path(tmpdir),
                autospec=True,
            ),
            mock.patch.object(pretrained, "DEFAULT_ARROW_DRIVE_ID", ""),
            self.assertRaises(ValueError) as ctx,
        ):
            pretrained.resolve_arrow_model_path(None)
        self.assertIn("DEFAULT_ARROW_DRIVE_ID", str(ctx.exception))
        self.assertIn("--arrow_model_path", str(ctx.exception))

    def test_none_and_drive_id_set_downloads_zip_and_returns_path(self):
        """When provided_path is None, no cached file, and Drive ID set, downloads zip and extracts .pt."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                mock.patch.object(
                    pretrained,
                    "get_default_models_dir",
                    return_value=pathlib.Path(tmpdir),
                    autospec=True,
                ),
                mock.patch.object(pretrained, "DEFAULT_ARROW_DRIVE_ID", "arrow_id_456"),
                mock.patch.object(
                    pretrained.gdown, "download", autospec=True
                ) as mock_download,
            ):
                out_path = pathlib.Path(tmpdir) / pretrained._ARROW_FILENAME

                def create_zip_with_checkpoint(url, output, **kwargs):
                    with zipfile.ZipFile(output, "w") as zf:
                        zf.writestr("arrow.pt", b"dummy")

                mock_download.side_effect = create_zip_with_checkpoint
                result = pretrained.resolve_arrow_model_path(None)
            self.assertEqual(result, str(out_path))
            self.assertTrue(pathlib.Path(out_path).is_file())
            mock_download.assert_called_once()
            call_args = mock_download.call_args[0]
            self.assertIn("arrow_id_456", call_args[0])
            self.assertTrue(call_args[1].endswith("_download.zip"))

    def test_legacy_cached_arrow_does_not_skip_versioned_download(self):
        """Stale legacy arrow.pt in cache does not satisfy versioned resolution."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = pathlib.Path(tmpdir)
            (cache_dir / "arrow.pt").write_text("stale")
            with (
                mock.patch.object(
                    pretrained,
                    "get_default_models_dir",
                    return_value=cache_dir,
                    autospec=True,
                ),
                mock.patch.object(
                    pretrained,
                    "DEFAULT_ARROW_DRIVE_ID",
                    "arrow_id_456",
                ),
                mock.patch.object(
                    pretrained.gdown, "download", autospec=True
                ) as mock_download,
            ):

                def create_zip_with_checkpoint(url, output, **kwargs):
                    with zipfile.ZipFile(output, "w") as zf:
                        zf.writestr("arrow.pt", b"fresh_arrow")

                mock_download.side_effect = create_zip_with_checkpoint
                result = pretrained.resolve_arrow_model_path(None)
            expected = cache_dir / pretrained._ARROW_FILENAME
            self.assertEqual(result, str(expected))
            self.assertEqual(expected.read_bytes(), b"fresh_arrow")
            mock_download.assert_called_once()

    def test_download_fails_to_create_zip_raises_runtimeerror(self):
        """When Drive ID is set but gdown does not create the zip, raises RuntimeError."""
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            mock.patch.object(
                pretrained,
                "get_default_models_dir",
                return_value=pathlib.Path(tmpdir),
                autospec=True,
            ),
            mock.patch.object(pretrained, "DEFAULT_ARROW_DRIVE_ID", "id456"),
            mock.patch.object(pretrained.gdown, "download", autospec=True),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                pretrained.resolve_arrow_model_path(None)
            self.assertIn(
                "Download from Drive did not produce file",
                str(ctx.exception),
            )


class ClearModelCacheTest(unittest.TestCase):
    """Tests for clear_model_cache."""

    def test_removes_cached_onset_and_arrow_files(self):
        """When both current and legacy cached files exist, all known default files are removed."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = pathlib.Path(tmpdir)
            onset_path = cache_dir / pretrained._ONSET_FILENAME
            arrow_path = cache_dir / pretrained._ARROW_FILENAME
            legacy_paths = [
                cache_dir / name for name in pretrained._LEGACY_CACHE_FILENAMES
            ]
            onset_path.write_text("onset")
            arrow_path.write_text("arrow")
            for legacy_path in legacy_paths:
                legacy_path.write_text("legacy")
            with mock.patch.object(
                pretrained,
                "get_default_models_dir",
                return_value=cache_dir,
                autospec=True,
            ):
                pretrained.clear_model_cache()
            self.assertFalse(onset_path.exists())
            self.assertFalse(arrow_path.exists())
            for legacy_path in legacy_paths:
                self.assertFalse(legacy_path.exists())

    def test_no_error_when_cache_dir_missing(self):
        """When cache directory does not exist, no error (get_default_models_dir still returns path)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = pathlib.Path(tmpdir) / "nonexistent"
            self.assertFalse(cache_dir.exists())
            with mock.patch.object(
                pretrained,
                "get_default_models_dir",
                return_value=cache_dir,
                autospec=True,
            ):
                pretrained.clear_model_cache()

    def test_no_error_when_files_missing(self):
        """When cached files do not exist, no error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = pathlib.Path(tmpdir)
            with mock.patch.object(
                pretrained,
                "get_default_models_dir",
                return_value=cache_dir,
                autospec=True,
            ):
                pretrained.clear_model_cache()
            self.assertEqual(list(cache_dir.iterdir()), [])

    def test_removes_only_known_checkpoint_files(self):
        """Only known default checkpoint filenames are removed; other files are left."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = pathlib.Path(tmpdir)
            (cache_dir / pretrained._ONSET_FILENAME).write_text("x")
            other_path = cache_dir / "other.pt"
            other_path.write_text("other")
            with mock.patch.object(
                pretrained,
                "get_default_models_dir",
                return_value=cache_dir,
                autospec=True,
            ):
                pretrained.clear_model_cache()
            self.assertFalse((cache_dir / pretrained._ONSET_FILENAME).exists())
            self.assertTrue(other_path.exists())
            self.assertEqual(other_path.read_text(), "other")


class RefreshModelCacheTest(unittest.TestCase):
    """Tests for refresh_model_cache."""

    def test_clears_then_downloads_both_models(self):
        """refresh_model_cache clears cache then calls resolve for both models."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = pathlib.Path(tmpdir)
            (cache_dir / pretrained._ONSET_FILENAME).write_text("old_onset")
            (cache_dir / pretrained._ARROW_FILENAME).write_text("old_arrow")
            resolved = str(cache_dir / "resolved.pt")
            with (
                mock.patch.object(
                    pretrained,
                    "get_default_models_dir",
                    return_value=cache_dir,
                    autospec=True,
                ),
                mock.patch.object(
                    pretrained,
                    "resolve_onset_model_path",
                    return_value=resolved,
                    autospec=True,
                ) as m_onset,
                mock.patch.object(
                    pretrained,
                    "resolve_arrow_model_path",
                    return_value=resolved,
                    autospec=True,
                ) as m_arrow,
            ):
                pretrained.refresh_model_cache()
            self.assertFalse((cache_dir / pretrained._ONSET_FILENAME).exists())
            self.assertFalse((cache_dir / pretrained._ARROW_FILENAME).exists())
            m_onset.assert_called_once_with(None)
            m_arrow.assert_called_once_with(None)

    def test_raises_when_onset_drive_id_empty(self):
        """When DEFAULT_ONSET_DRIVE_ID is empty, refresh raises ValueError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = pathlib.Path(tmpdir)
            with (
                mock.patch.object(
                    pretrained,
                    "get_default_models_dir",
                    return_value=cache_dir,
                    autospec=True,
                ),
                mock.patch.object(pretrained, "DEFAULT_ONSET_DRIVE_ID", ""),
            ):
                with self.assertRaises(ValueError) as ctx:
                    pretrained.refresh_model_cache()
                self.assertIn("DEFAULT_ONSET_DRIVE_ID", str(ctx.exception))


class PretrainedCacheEnvAndErrorsTest(unittest.TestCase):
    def test_windows_cache_dir_and_mert_cache_env(self):
        fake_home = pathlib.Path(tempfile.gettempdir()) / "win_home"
        with (
            mock.patch.object(os, "name", "nt"),
            mock.patch.object(pathlib, "Path", pathlib.PurePosixPath),
            mock.patch.dict(os.environ, {"LOCALAPPDATA": "/custom_app"}, clear=False),
        ):
            self.assertEqual(
                pretrained.get_default_cache_dir(),
                pathlib.PurePosixPath("/custom_app") / "stepcovnet",
            )

        class _FakePosixPath(pathlib.PurePosixPath):
            @classmethod
            def home(cls) -> pathlib.Path:
                return fake_home

        with (
            mock.patch.object(os, "name", "nt"),
            mock.patch.object(pathlib, "Path", _FakePosixPath),
            mock.patch.dict(os.environ, {"LOCALAPPDATA": ""}, clear=False),
        ):
            self.assertEqual(
                pretrained.get_default_cache_dir(), fake_home / "stepcovnet"
            )

        with mock.patch.dict(os.environ, {"STEPCOVNET_MERT_CACHE_DIR": "off"}):
            self.assertIsNone(pretrained.get_default_mert_cache_dir())
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                pretrained.get_default_mert_cache_dir(),
                pretrained.get_default_cache_dir() / "mert_cache",
            )
        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch.dict(os.environ, {"STEPCOVNET_MERT_CACHE_DIR": tmpdir}):
                self.assertEqual(
                    pretrained.get_default_mert_cache_dir(), pathlib.Path(tmpdir)
                )
            with mock.patch.dict(os.environ, {"STEPCOVNET_MERT_CACHE_DIR": "  "}):
                self.assertEqual(
                    pretrained.get_default_mert_cache_dir(),
                    pretrained.get_default_cache_dir() / "mert_cache",
                )

    def test_clear_mert_cache_and_missing_extracted_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = pathlib.Path(tmpdir)
            with mock.patch.object(
                pretrained,
                "get_default_mert_cache_dir",
                return_value=cache_dir / "absent",
                autospec=True,
            ):
                self.assertEqual(pretrained.clear_mert_cache(), 0)

            (cache_dir / "a.mert.npy").write_bytes(b"1")
            (cache_dir / "sub.mert.npy").mkdir()
            (cache_dir / "keep.txt").write_text("ok", encoding="utf-8")
            with mock.patch.object(
                pretrained,
                "get_default_mert_cache_dir",
                return_value=cache_dir,
                autospec=True,
            ):
                self.assertEqual(pretrained.clear_mert_cache(), 1)
            self.assertTrue((cache_dir / "keep.txt").is_file())

            # Note: unreachable RuntimeError after successful extract is tested via
            # zipfile containing valid .pt when gdown succeeds; simulate missing file
            # after extraction by mocking Path.is_file only on the 2nd check for cached path.
            onset_cached = cache_dir / pretrained._ONSET_FILENAME
            arrow_cached = cache_dir / pretrained._ARROW_FILENAME
            orig_is_file = pathlib.Path.is_file

            def _make_zip(_url: str, output: str, **_kw: object) -> None:
                with zipfile.ZipFile(output, "w") as zf:
                    zf.writestr("model.pt", b"x")

            def _hide_extracted(self: pathlib.Path) -> bool:
                if self in (onset_cached, arrow_cached):
                    return False
                return orig_is_file(self)

            with (
                mock.patch.object(
                    pretrained,
                    "get_default_models_dir",
                    return_value=cache_dir,
                    autospec=True,
                ),
                mock.patch.object(pretrained, "DEFAULT_ONSET_DRIVE_ID", "id1"),
                mock.patch.object(pretrained, "DEFAULT_ARROW_DRIVE_ID", "id2"),
                mock.patch.object(
                    pretrained.gdown, "download", side_effect=_make_zip, autospec=True
                ),
                mock.patch.object(
                    pathlib.Path, "is_file", side_effect=_hide_extracted, autospec=True
                ),
            ):
                with self.assertRaises(RuntimeError):
                    pretrained.resolve_onset_model_path(None)
                with self.assertRaises(RuntimeError):
                    pretrained.resolve_arrow_model_path(None)

    def test_portable_cache_dir_and_app_root_env_overrides(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir) / "portable"
            explicit = pathlib.Path(tmpdir) / "custom_cache"
            with mock.patch.dict(
                os.environ,
                {
                    pretrained.APP_ROOT_ENV_VAR: str(root),
                    pretrained.CACHE_DIR_ENV_VAR: "",
                },
                clear=True,
            ):
                self.assertEqual(pretrained.get_default_cache_dir(), root / "cache")
            with mock.patch.dict(
                os.environ,
                {
                    pretrained.APP_ROOT_ENV_VAR: str(root),
                    pretrained.CACHE_DIR_ENV_VAR: str(explicit),
                },
                clear=True,
            ):
                self.assertEqual(pretrained.get_default_cache_dir(), explicit)

    def test_lazy_getattr_unknown_attribute_raises(self):
        with self.assertRaises(AttributeError):
            _ = pretrained.__getattr__("not_a_real_symbol")
