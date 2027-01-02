from __future__ import annotations

import errno
import hashlib
import inspect
import json
import os
import pathlib
import tempfile
import threading
import types
import unittest
from unittest import mock

from stepcovnet.desktop import models as desktop_models
from stepcovnet.generator import presets
from tests.desktop import _models_test_helpers as _h


class ModelsStorageAndImportEdgesTest(unittest.TestCase):
    def test_resolve_app_root_env_and_repo_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_root = pathlib.Path(tmp) / "portable"
            env_root.mkdir()
            with mock.patch.dict(
                os.environ, {presets.APP_ROOT_ENV_VAR: str(env_root)}, clear=False
            ):
                self.assertEqual(desktop_models.resolve_app_root(), env_root.resolve())
                self.assertEqual(
                    desktop_models.resolve_app_root("   "), env_root.resolve()
                )
            with mock.patch.dict(
                os.environ, {presets.APP_ROOT_ENV_VAR: ""}, clear=False
            ):
                self.assertEqual(desktop_models.resolve_app_root(), presets.repo_root())

    def test_directory_size_bytes_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            self.assertEqual(desktop_models.directory_size_bytes(tmp_p / "missing"), 0)
            regular = tmp_p / "single.bin"
            regular.write_bytes(b"abc")
            self.assertEqual(desktop_models.directory_size_bytes(regular), 0)
            self.assertEqual(
                desktop_models.directory_size_bytes(_h._BadResolvePath(tmp_p)), 0
            )

            scan_dir = tmp_p / "scan"
            sub_dir = scan_dir / "nested"
            sub_dir.mkdir(parents=True)
            good = scan_dir / "good.bin"
            good.write_bytes(b"1234")
            flaky = sub_dir / "flaky.bin"
            flaky.write_bytes(b"999999")
            link = scan_dir / "link.bin"
            link.symlink_to(good)

            orig_stat = pathlib.Path.stat

            def _flaky_stat(
                self_path: pathlib.Path, *, follow_symlinks: bool = True
            ) -> os.stat_result:
                if self_path.name == "flaky.bin":
                    raise OSError(errno.EIO, "io failure")
                return orig_stat(self_path, follow_symlinks=follow_symlinks)

            with mock.patch.object(
                pathlib.Path, "stat", side_effect=_flaky_stat, autospec=True
            ):
                self.assertEqual(desktop_models.directory_size_bytes(scan_dir), 4)

    def test_import_edge_cases_and_clear_cache_unlink_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            root = tmp_p / "app"
            pdir = root / "app" / "configs" / "generation"
            src_dir = tmp_p / "incoming"
            outside_dir = tmp_p / "outside"
            cache_dir = tmp_p / "cache"
            src_dir.mkdir(parents=True)
            outside_dir.mkdir(parents=True)
            (root / "models").mkdir(parents=True)
            (root / "models" / "escape_link").symlink_to(
                outside_dir, target_is_directory=True
            )

            s1_bytes = b"s1-data"
            s2_bytes = b"s2-data"
            ms_bytes = b"ms-data"
            kp_bytes = b"kp-data"
            trav_bytes = b"trav-data"
            sym_bytes = b"sym-data"
            extra_bytes = b"extra-data"

            _h._write_preset(
                pdir,
                "fast",
                "models/release/s1.pt",
                hashlib.sha256(s1_bytes).hexdigest(),
                "models/release/s2.pt",
                "",
                extra_s2_models=[
                    {
                        "path": "../escape.pt",
                        "weight": 1.0,
                        "sha256": hashlib.sha256(trav_bytes).hexdigest(),
                    },
                    {
                        "path": "models/escape_link/out.pt",
                        "weight": 1.0,
                        "sha256": hashlib.sha256(sym_bytes).hexdigest(),
                    },
                ],
                meta_stacker_path="models/release/meta.pt",
                meta_stacker_sha256=hashlib.sha256(ms_bytes).hexdigest(),
                kind_planner_path="models/release/kp.pt",
                kind_planner_sha256=hashlib.sha256(kp_bytes).hexdigest(),
            )
            # Duplicate relative path in second preset + invalid third preset.
            _h._write_preset(
                pdir,
                "dup",
                "models/release/s1.pt",
                "",
                "models/release/s2.pt",
                "",
            )
            (pdir / "broken.json").write_text(
                json.dumps({"schema_version": 999}), encoding="utf-8"
            )

            (src_dir / "not_a_file.pt").mkdir()
            (src_dir / "a.pt").write_bytes(s1_bytes)
            (src_dir / "s2.pt").write_bytes(s2_bytes)
            (src_dir / "m.pt").write_bytes(ms_bytes)
            (src_dir / "k.pt").write_bytes(kp_bytes)
            (src_dir / "trav.pt").write_bytes(trav_bytes)
            (src_dir / "sym.pt").write_bytes(sym_bytes)
            (src_dir / "extra.pt").write_bytes(extra_bytes)

            env = {
                presets.APP_ROOT_ENV_VAR: str(root),
                presets.PRESETS_ENV_VAR: str(pdir),
                "STEPCOVNET_CACHE_DIR": str(cache_dir),
            }
            with mock.patch.dict(os.environ, env, clear=False):
                imported = desktop_models.import_local_models_folder(
                    src_dir, app_root=root
                )
                self.assertEqual(
                    sorted(imported),
                    [
                        "models/imported/extra.pt",
                        "models/release/kp.pt",
                        "models/release/meta.pt",
                        "models/release/s1.pt",
                        "models/release/s2.pt",
                    ],
                )
                self.assertFalse((outside_dir / "out.pt").exists())

                # Re-importing directly from models/imported exercises same-path skip.
                reimported = desktop_models.import_local_models_folder(
                    root / "models" / "imported", app_root=root
                )
                self.assertEqual(reimported, ["models/imported/extra.pt"])

                # clear_desktop_cache skips nested dirs and ignores unlink OSError.
                nested_dir = cache_dir / "previews" / "nested"
                nested_dir.mkdir(parents=True)
                (nested_dir / "ok.bin").write_bytes(b"ok")
                (nested_dir / "locked.bin").write_bytes(b"no")
                orig_unlink = pathlib.Path.unlink

                def _flaky_unlink(
                    self_path: pathlib.Path, missing_ok: bool = False
                ) -> None:
                    if self_path.name == "locked.bin":
                        raise OSError("locked")
                    orig_unlink(self_path, missing_ok=missing_ok)

                with mock.patch.object(
                    pathlib.Path, "unlink", side_effect=_flaky_unlink, autospec=True
                ):
                    removed = desktop_models.clear_desktop_cache()
                self.assertEqual(removed, 1)

    def test_storage_symlinks_import_failure_removal_and_download_thread_errors(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            root = tmp_p / "app"
            cache_dir = tmp_p / "cache"
            pdir = root / "app" / "configs" / "generation"
            outside_dir = tmp_p / "outside"
            outside_dir.mkdir(parents=True)
            (root / "models" / "release").mkdir(parents=True)
            (root / "models" / "escape_link").symlink_to(
                outside_dir, target_is_directory=True
            )
            (root / "outside").mkdir(parents=True)
            (root / "outside" / "ext.pt").write_bytes(b"ext")

            s1 = root / "models" / "release" / "s1.pt"
            s2 = root / "models" / "release" / "s2.pt"
            stat_err_pt = root / "models" / "release" / "stat_err.pt"
            unlink_err_pt = root / "models" / "release" / "unlink_err.pt"
            s1.write_bytes(b"stage1")
            s2.write_bytes(b"stage2")
            stat_err_pt.write_bytes(b"stat-err")
            unlink_err_pt.write_bytes(b"unlink-err")
            sym_pt = root / "models" / "release" / "sym.pt"
            sym_pt.symlink_to(s1)

            _h._write_preset(
                pdir,
                "fast",
                "models/release/s1.pt",
                "",
                "models/release/s2.pt",
                "",
                extra_s2_models=[
                    {"path": "../escape.pt", "weight": 1.0, "sha256": ""},
                    {"path": "models/escape_link/out.pt", "weight": 1.0, "sha256": ""},
                    {"path": "outside/ext.pt", "weight": 1.0, "sha256": ""},
                    {"path": "models/release/sym.pt", "weight": 1.0, "sha256": ""},
                    {"path": "models/release/stat_err.pt", "weight": 1.0, "sha256": ""},
                    {
                        "path": "models/release/unlink_err.pt",
                        "weight": 1.0,
                        "sha256": "",
                    },
                ],
            )
            hf_dir = cache_dir / "hf_cache"
            hf_dir.mkdir(parents=True)
            (hf_dir / "real.bin").write_bytes(b"1234")
            (hf_dir / "hf_stat_err.bin").write_bytes(b"9999")
            (hf_dir / "sym.bin").symlink_to(hf_dir / "real.bin")

            orig_stat = pathlib.Path.stat
            orig_unlink = pathlib.Path.unlink
            orig_rmdir = pathlib.Path.rmdir

            def _flaky_stat(
                self_p: pathlib.Path, *, follow_symlinks: bool = True
            ) -> os.stat_result:
                if (
                    follow_symlinks
                    and self_p.name in {"hf_stat_err.bin", "stat_err.pt"}
                    and not any(
                        fr.function in {"is_file", "exists"}
                        for fr in inspect.stack()[:8]
                    )
                ):
                    raise OSError("stat fail")
                return orig_stat(self_p, follow_symlinks=follow_symlinks)

            def _flaky_unlink(self_p: pathlib.Path, missing_ok: bool = False) -> None:
                if self_p.name in {"unlink_err.pt", "junc_ok", "junc_fail"}:
                    raise OSError("unlink fail")
                orig_unlink(self_p, missing_ok=missing_ok)

            def _flaky_rmdir(self_p: pathlib.Path) -> None:
                if self_p.name == "junc_fail":
                    raise OSError("rmdir fail")
                if self_p.name == "junc_ok":
                    orig_unlink(self_p, missing_ok=True)
                    return
                orig_rmdir(self_p)

            env = {
                presets.APP_ROOT_ENV_VAR: str(root),
                presets.PRESETS_ENV_VAR: str(pdir),
                "STEPCOVNET_CACHE_DIR": str(cache_dir),
            }
            with mock.patch.dict(os.environ, env, clear=False):
                with mock.patch.object(
                    pathlib.Path, "stat", side_effect=_flaky_stat, autospec=True
                ):
                    ov = desktop_models.get_models_overview(
                        desktop_models.ModelSessionCache(), app_root=root
                    )
                fast_ov = next(p for p in ov["presets"] if p["key"] == "fast")
                self.assertEqual(
                    fast_ov["removable_bytes"],
                    len(b"stage1") + len(b"stage2") + len(b"unlink-err"),
                )

                # Remove preset without session_cache; hits stat/unlink OSErrors
                # and symlink skip in _prune_empty_dirs.
                with (
                    mock.patch.object(
                        pathlib.Path, "stat", side_effect=_flaky_stat, autospec=True
                    ),
                    mock.patch.object(
                        pathlib.Path, "unlink", side_effect=_flaky_unlink, autospec=True
                    ),
                ):
                    rem, _ = desktop_models.remove_installed_models(
                        "fast", session_cache=None, app_root=root
                    )
                self.assertGreaterEqual(rem, 3)

                # Remove preset when models/ root is absent -> _prune_empty_dirs
                # early return.
                empty_root = tmp_p / "empty_app"
                empty_root.mkdir()
                self.assertEqual(
                    desktop_models.remove_installed_models("fast", app_root=empty_root),
                    (0, 0),
                )

                # Remove preset when models/ itself is a symlink -> (0, 0), and
                # get_models_overview never counts symlinked models/ or fallback
                # STEPCOVNET_APP_ROOT checkpoints or symlinked cache_dir/models.
                (outside_dir / "ext_huge.pt").write_bytes(b"z" * 4096)
                (outside_dir / "release").mkdir(parents=True, exist_ok=True)
                (outside_dir / "release" / "s1.pt").write_bytes(b"q" * 7000)
                (root / "models" / "imported").mkdir(parents=True, exist_ok=True)
                (root / "models" / "imported" / "notes.txt").write_text(
                    "ignore", encoding="utf-8"
                )
                (root / "models" / "imported" / "linked_sub").symlink_to(
                    outside_dir, target_is_directory=True
                )
                ov_non_pt = desktop_models.get_models_overview(
                    desktop_models.ModelSessionCache(), app_root=root
                )
                self.assertLess(ov_non_pt["disk"]["models_bytes"], 4096)

                sym_root = tmp_p / "sym_app"
                sym_root.mkdir()
                (sym_root / "models").symlink_to(outside_dir, target_is_directory=True)
                sym_cache = tmp_p / "sym_cache"
                sym_cache.mkdir()
                (sym_cache / "models").symlink_to(outside_dir, target_is_directory=True)
                with mock.patch.dict(
                    os.environ, {"STEPCOVNET_CACHE_DIR": str(sym_cache)}, clear=False
                ):
                    ov_sym = desktop_models.get_models_overview(
                        desktop_models.ModelSessionCache(), app_root=sym_root
                    )
                self.assertEqual(ov_sym["disk"]["models_bytes"], 0)
                self.assertEqual(
                    desktop_models.remove_installed_models("fast", app_root=sym_root),
                    (0, 0),
                )

                # Remove all exercises symlinked subdirs (unlink -> rmdir fallback
                # + rmdir failure) & stat OSError.
                (root / "models" / "sym_ok").symlink_to(
                    outside_dir, target_is_directory=True
                )
                (root / "models" / "junc_ok").symlink_to(
                    outside_dir, target_is_directory=True
                )
                (root / "models" / "junc_fail").symlink_to(
                    outside_dir, target_is_directory=True
                )
                (root / "models" / "stat_err.pt").write_bytes(b"abc")
                with (
                    mock.patch.object(
                        pathlib.Path, "stat", side_effect=_flaky_stat, autospec=True
                    ),
                    mock.patch.object(
                        pathlib.Path, "unlink", side_effect=_flaky_unlink, autospec=True
                    ),
                    mock.patch.object(
                        pathlib.Path, "rmdir", side_effect=_flaky_rmdir, autospec=True
                    ),
                ):
                    rem_all, _ = desktop_models.remove_installed_models(
                        "all", app_root=root
                    )
                self.assertGreaterEqual(rem_all, 3)
                orig_unlink(root / "models" / "junc_fail", missing_ok=True)

                # Import copy failure cleans up partial temp file and re-raises.
                src_fail = tmp_p / "src_fail"
                src_fail.mkdir()
                (src_fail / "fail.pt").write_bytes(b"payload")

                def _boom_copy(_src: object, dst: pathlib.Path) -> None:
                    dst.write_bytes(b"partial")
                    raise OSError("disk full")

                with (
                    mock.patch.object(
                        desktop_models.shutil,
                        "copy2",
                        side_effect=_boom_copy,
                        autospec=True,
                    ),
                    self.assertRaises(OSError),
                ):
                    desktop_models.import_local_models_folder(src_fail, app_root=root)
                self.assertEqual(
                    list((root / "models" / "imported").glob("*.part")), []
                )

            # ModelDownloadManager.start marks snapshot error if thread.start fails.
            mgr = desktop_models.ModelDownloadManager(app_root=root)
            with (
                mock.patch.object(
                    threading.Thread,
                    "start",
                    side_effect=RuntimeError("thread limit"),
                    autospec=True,
                ),
                self.assertRaises(RuntimeError),
            ):
                mgr.start("fast")
            self.assertFalse(mgr.is_running())

            # ModelSessionCache.status uses max(allocated, reserved) and
            # get_device_properties.
            vram_cache = desktop_models.ModelSessionCache()
            with (
                mock.patch.object(
                    desktop_models.torch.cuda,
                    "is_available",
                    return_value=True,
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.torch.cuda,
                    "memory_allocated",
                    return_value=128 * 1024 * 1024,
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.torch.cuda,
                    "memory_reserved",
                    return_value=256 * 1024 * 1024,
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.torch.cuda,
                    "get_device_properties",
                    return_value=types.SimpleNamespace(total_memory=8192 * 1024 * 1024),
                    autospec=True,
                ),
            ):
                vram_st = vram_cache.status()
            self.assertEqual(vram_st["vram_mb"], 256.0)
            self.assertEqual(vram_st["vram_total_mb"], 8192.0)

            with (
                mock.patch.object(
                    desktop_models.torch.cuda,
                    "is_available",
                    return_value=True,
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.torch.cuda,
                    "memory_allocated",
                    side_effect=RuntimeError("cuda"),
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.torch.cuda,
                    "get_device_properties",
                    side_effect=RuntimeError("cuda"),
                    autospec=True,
                ),
            ):
                vram_err = vram_cache.status()
            self.assertEqual(vram_err["vram_mb"], 0.0)
            self.assertIsNone(vram_err["vram_total_mb"])

            with mock.patch.object(
                desktop_models.torch.cuda,
                "is_available",
                return_value=False,
                autospec=True,
            ):
                vram_cpu = vram_cache.status()
            self.assertEqual(vram_cpu["vram_mb"], 0.0)
            self.assertIsNone(vram_cpu["vram_total_mb"])

            # release_aux_feature_models(evict=True) also evicts Beat This! LRU cache.
            with mock.patch.object(
                desktop_models.beat_this_model,
                "clear_cached_bundles",
                wraps=desktop_models.beat_this_model.clear_cached_bundles,
                autospec=True,
            ) as m_bt_clear:
                desktop_models.release_aux_feature_models(evict=True)
            m_bt_clear.assert_called_once()

    def test_storage_helpers_handle_enametoolong_and_rglob_oserror(self) -> None:
        from stepcovnet.desktop import models_storage

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            too_long = tmp_p / ("d" * 300)
            self.assertEqual(models_storage.directory_size_bytes(too_long), 0)
            self.assertEqual(models_storage.directory_size_no_follow(too_long), 0)
            models_storage.prune_empty_dirs(too_long)

            # Fail-closed is_reparse_or_symlink & _safe_is_dir under OSError (Py3.12-3.14).
            with mock.patch.object(
                pathlib.Path,
                "is_symlink",
                side_effect=OSError("permission denied"),
                autospec=True,
            ):
                self.assertTrue(models_storage.is_reparse_or_symlink(tmp_p))
            with mock.patch.object(
                pathlib.Path,
                "is_dir",
                side_effect=OSError("permission denied"),
                autospec=True,
            ):
                self.assertEqual(models_storage.directory_size_no_follow(tmp_p), 0)
                models_storage.prune_empty_dirs(tmp_p)

            root = tmp_p / "app"
            pdir = root / "app" / "configs" / "generation"
            _h._write_preset(
                pdir, "fast", "models/release/s1.pt", "", "models/release/s2.pt", ""
            )
            self.assertEqual(
                models_storage.preset_resolved_paths("fast", app_root=too_long), []
            )

            # rglob OSError mid-scan returns partial total cleanly instead of raising.
            scan_dir = tmp_p / "scan_err"
            scan_dir.mkdir()
            (scan_dir / "ok.bin").write_bytes(b"1234")

            def _failing_rglob(_self: pathlib.Path, _pattern: str) -> object:
                yield scan_dir / "ok.bin"
                raise OSError("dir read failed")

            with mock.patch.object(
                pathlib.Path, "rglob", side_effect=_failing_rglob, autospec=True
            ):
                self.assertEqual(models_storage.directory_size_bytes(scan_dir), 4)

            # preset_resolved_paths returns [] if models_root.resolve() raises RuntimeError,
            # and skips local_path if is_symlink() raises OSError (never enqueues for delete).
            (root / "models" / "release").mkdir(parents=True, exist_ok=True)
            (root / "models" / "release" / "s1.pt").write_bytes(b"ok")
            env = {
                presets.APP_ROOT_ENV_VAR: str(root),
                presets.PRESETS_ENV_VAR: str(pdir),
            }
            real_resolve = pathlib.Path.resolve

            def _loop_models_resolve(
                self_p: pathlib.Path, strict: bool = False
            ) -> pathlib.Path:
                if self_p == root / "models":
                    raise RuntimeError("Symlink loop")
                return real_resolve(self_p, strict=strict)

            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch.object(
                    pathlib.Path,
                    "resolve",
                    side_effect=_loop_models_resolve,
                    autospec=True,
                ),
            ):
                self.assertEqual(
                    models_storage.preset_resolved_paths("fast", app_root=root), []
                )

            real_is_symlink = pathlib.Path.is_symlink

            def _fail_s1_symlink(self_p: pathlib.Path) -> bool:
                if self_p.name == "s1.pt":
                    raise OSError("reparse read failed")
                return real_is_symlink(self_p)

            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch.object(
                    pathlib.Path,
                    "is_symlink",
                    side_effect=_fail_s1_symlink,
                    autospec=True,
                ),
            ):
                self.assertEqual(
                    models_storage.preset_resolved_paths("fast", app_root=root), []
                )


if __name__ == "__main__":
    unittest.main()
