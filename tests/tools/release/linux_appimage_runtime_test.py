from __future__ import annotations

import pathlib
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from unittest import mock

from tools.release import linux_appimage_runtime


class LinuxAppImageRuntimeTest(unittest.TestCase):
    def test_render_linux_appdata_xml_and_validation(self) -> None:
        xml_text = linux_appimage_runtime.render_linux_appdata_xml(
            version="2.1.0", release_date="2026-12-25"
        )
        root = ET.fromstring(xml_text)
        self.assertEqual(root.tag, "component")
        self.assertEqual(root.attrib["type"], "desktop-application")
        self.assertEqual(root.findtext("id"), "net.stepcov.desktop")
        self.assertEqual(root.findtext("project_license"), "Apache-2.0")
        self.assertEqual(root.findtext("metadata_license"), "CC0-1.0")
        self.assertEqual(root.findtext("launchable"), "stepcovnet.desktop")
        self.assertEqual(root.findtext("developer_name"), "cpuguy96")
        # Ubuntu 22.04 appstreamcli 0.15 rejects newer url types like vcs-browser.
        allowed_url_types = {
            "homepage",
            "bugtracker",
            "faq",
            "help",
            "donation",
            "translate",
            "contact",
        }
        url_nodes = root.findall("url")
        self.assertTrue(url_nodes)
        for node in url_nodes:
            self.assertIn(node.attrib.get("type"), allowed_url_types)
        self.assertIsNone(root.find("developer"))
        rel = root.find("./releases/release")
        assert rel is not None
        self.assertEqual(rel.attrib["version"], "2.1.0")
        self.assertEqual(rel.attrib["date"], "2026-12-25")

        # Default date uses UTC YYYY-MM-DD cleanly.
        default_xml = linux_appimage_runtime.render_linux_appdata_xml(version="2.1.0")
        self.assertIn('version="2.1.0"', default_xml)

        with self.assertRaisesRegex(ValueError, "YYYY-MM-DD"):
            linux_appimage_runtime.render_linux_appdata_xml(
                version="2.1.0", release_date="25-12-2026"
            )
        with self.assertRaisesRegex(ValueError, "Unsafe characters"):
            linux_appimage_runtime.render_linux_appdata_xml(
                version="../bad", release_date="2026-12-25"
            )

    def test_is_safe_bundle_lib_filtering(self) -> None:
        self.assertTrue(linux_appimage_runtime.is_safe_bundle_lib("libxcb-cursor.so.0"))
        self.assertTrue(linux_appimage_runtime.is_safe_bundle_lib("libXdamage.so.1"))
        self.assertTrue(linux_appimage_runtime.is_safe_bundle_lib("libmd.so.0"))
        self.assertFalse(linux_appimage_runtime.is_safe_bundle_lib("libnss3.so"))
        self.assertFalse(linux_appimage_runtime.is_safe_bundle_lib("libc.so.6"))
        self.assertFalse(linux_appimage_runtime.is_safe_bundle_lib("libGL.so.1"))
        self.assertFalse(linux_appimage_runtime.is_safe_bundle_lib("libEGL.so.1"))
        self.assertFalse(linux_appimage_runtime.is_safe_bundle_lib("libxcb.so.1"))
        self.assertFalse(linux_appimage_runtime.is_safe_bundle_lib("libxcb-dri3.so.0"))
        self.assertFalse(linux_appimage_runtime.is_safe_bundle_lib("libdbus-1.so.3"))
        self.assertFalse(linux_appimage_runtime.is_safe_bundle_lib("libglib-2.0.so.0"))
        self.assertFalse(linux_appimage_runtime.is_safe_bundle_lib(""))

    def test_run_ldd_parsing_and_error(self) -> None:
        sample_stdout = (
            "\tlinux-vdso.so.1 (0x00007fff)\n"
            "\tlibxcb-cursor.so.0 => /lib/x86_64-linux-gnu/libxcb-cursor.so.0 (0x0001)\n"
            "\tlibmissing.so.1 => not found\n"
            "\t => /ignored\n"
            "\tlibweird.so => relative/path.so\n"
        )
        with mock.patch.object(
            linux_appimage_runtime.subprocess,
            "run",
            return_value=subprocess.CompletedProcess(
                args=[], returncode=0, stdout=sample_stdout, stderr=""
            ),
            autospec=True,
        ) as m_run:
            deps = linux_appimage_runtime._run_ldd(
                pathlib.Path("/tmp/bin"),
                extra_lib_dirs=[pathlib.Path("/tmp/qtlib")],
            )
            self.assertEqual(
                deps,
                [
                    (
                        "libxcb-cursor.so.0",
                        pathlib.Path("/lib/x86_64-linux-gnu/libxcb-cursor.so.0"),
                    ),
                    ("libmissing.so.1", None),
                ],
            )
            env_passed = m_run.call_args.kwargs["env"]
            self.assertIn("/tmp/qtlib", env_passed["LD_LIBRARY_PATH"])

        with (
            mock.patch.object(
                linux_appimage_runtime.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    args=[], returncode=1, stdout="", stderr="not a dynamic executable"
                ),
                autospec=True,
            ),
            self.assertRaisesRegex(RuntimeError, "ldd failed"),
        ):
            linux_appimage_runtime._run_ldd(pathlib.Path("/tmp/bin"))

    def test_prune_bundled_runtime_and_bundle_qt_system_libs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            appdir = tmp_p / "AppDir"
            py_root = appdir / "usr" / "python"
            py_lib = py_root / "lib" / "python3.13"
            sp = py_lib / "site-packages"
            (py_root / "include").mkdir(parents=True)
            (py_root / "include" / "Python.h").write_bytes(b"h" * 64)
            (py_lib / "test" / "nested").mkdir(parents=True)
            (py_lib / "test" / "t.py").write_bytes(b"t" * 128)
            (py_lib / "test" / "link").symlink_to("t.py")

            pyside = sp / "PySide6"
            qt_lib = pyside / "Qt" / "lib"
            qt_plugins = pyside / "Qt" / "plugins"
            qt_libexec = pyside / "Qt" / "libexec"
            qt_trans = pyside / "Qt" / "translations"
            for d in (
                qt_lib,
                qt_plugins / "platforms",
                qt_plugins / "designer",
                qt_libexec,
                qt_trans / "qtwebengine_locales",
                pyside / "Qt" / "qml",
                sp / "shiboken6",
                sp / "torch" / "include",
                sp / "scipy" / "stats" / "tests",
            ):
                d.mkdir(parents=True, exist_ok=True)

            (pyside / "QtCore.abi3.so").write_bytes(b"core")
            (pyside / "Qt3DRender.abi3.so").write_bytes(b"3d")
            (pyside / "QtCore.pyi").write_bytes(b"stub")
            (pyside / "assistant").write_bytes(b"tool")
            (pyside / "Qt" / "qml" / "dummy.qml").write_bytes(b"qml")
            (qt_trans / "assistant_de.qm").write_bytes(b"qm")
            (qt_trans / "qtwebengine_locales" / "en-US.pak").write_bytes(b"en")
            (qt_trans / "qtwebengine_locales" / "fr.pak").write_bytes(b"fr")
            (qt_plugins / "platforms" / "libqxcb.so").write_bytes(b"xcb")
            (qt_plugins / "platforms" / "libqvnc.so").write_bytes(b"vnc")
            (qt_plugins / "designer" / "libqquickwidget.so").write_bytes(b"des")
            (qt_libexec / "QtWebEngineProcess").write_bytes(b"web")

            keep_so = qt_lib / "libQt6Core.so.6"
            keep_so.write_bytes(b"qcore")
            trans_so = qt_lib / "libicudata.so.73"
            trans_so.write_bytes(b"icu")
            drop_so = qt_lib / "libQt63DCore.so.6"
            drop_so.write_bytes(b"drop3d")

            (sp / "shiboken6" / "Shiboken.pyi").write_bytes(b"stub")
            (sp / "torch" / "include" / "torch.h").write_bytes(b"th")
            (sp / "scipy" / "stats" / "tests" / "test_x.py").write_bytes(b"st")
            # A regular file named "tests" should not be removed as a directory.
            (sp / "scipy" / "tests").write_bytes(b"marker-file")

            # Fake host libs for bundle_qt_system_libs.
            host_lib = tmp_p / "host_lib"
            host_lib.mkdir()
            xcb_cursor = host_lib / "libxcb-cursor.so.0.0.0"
            xcb_cursor.write_bytes(b"xcb-cursor")
            xcb_util = host_lib / "libxcb-util.so.1"
            xcb_util.write_bytes(b"xcb-util")
            libc = host_lib / "libc.so.6"
            libc.write_bytes(b"libc")

            def _fake_ldd(
                binary: pathlib.Path, _dirs: object
            ) -> list[tuple[str, pathlib.Path | None]]:
                if binary.name == "QtCore.abi3.so":
                    return [
                        ("libQt6Core.so.6", keep_so),
                        ("libxcb-internal.so.0", keep_so),
                        ("libc.so.6", libc),
                        ("libmissing.so.1", None),
                    ]
                if binary.name == "libQt6Core.so.6":
                    return [
                        ("libicudata.so.73", trans_so),
                        ("libQt6Core.so.6", keep_so),
                    ]
                if binary.name == "libqxcb.so":
                    return [
                        ("libQt6Core.so.6", keep_so),
                        ("libxcb-cursor.so.0", xcb_cursor),
                        ("libxcb-cursor.so.0", xcb_cursor),
                        ("libXdamage.so.1", host_lib / "nonexistent.so"),
                    ]
                if binary.name == "libxcb-cursor.so.0.0.0":
                    return [
                        ("libxcb-util.so.1", xcb_util),
                        ("libxcb-util-alias.so.1", xcb_util),
                        ("libxcb-cursor.so.0", xcb_cursor),
                    ]
                return []

            stats = linux_appimage_runtime.prune_bundled_runtime(
                py_root, ldd_fn=_fake_ldd
            )
            self.assertGreater(stats.removed_files, 5)
            self.assertGreater(stats.removed_bytes, 0)
            self.assertEqual(stats.kept_qt_libs, 2)
            self.assertTrue((pyside / "QtCore.abi3.so").is_file())
            self.assertFalse((pyside / "Qt3DRender.abi3.so").exists())
            self.assertFalse((pyside / "assistant").exists())
            self.assertTrue((qt_trans / "qtwebengine_locales" / "en-US.pak").is_file())
            self.assertFalse((qt_trans / "qtwebengine_locales" / "fr.pak").exists())
            self.assertTrue((qt_plugins / "platforms" / "libqxcb.so").is_file())
            self.assertFalse((qt_plugins / "platforms" / "libqvnc.so").exists())
            self.assertFalse((qt_plugins / "designer").exists())
            self.assertTrue(keep_so.is_file())
            self.assertTrue(trans_so.is_file())
            self.assertFalse(drop_so.exists())
            self.assertFalse((sp / "torch" / "include").exists())
            self.assertFalse((sp / "scipy" / "stats" / "tests").exists())

            bundled_libs = linux_appimage_runtime.bundle_qt_system_libs(
                appdir, python_root=py_root, ldd_fn=_fake_ldd
            )
            self.assertEqual(
                bundled_libs,
                ["libxcb-cursor.so.0", "libxcb-util-alias.so.1", "libxcb-util.so.1"],
            )
            self.assertTrue((sp / "scipy" / "tests").is_file())
            self.assertTrue((appdir / "usr" / "lib" / "libxcb-cursor.so.0").is_file())
            self.assertTrue((appdir / "usr" / "lib" / "libxcb-util.so.1").is_file())
            self.assertFalse((appdir / "usr" / "lib" / "libc.so.6").exists())

            # Minimal PySide6/Qt/lib without plugins/ or libexec/ covers absent optional dirs cleanly.
            min_py = tmp_p / "minimal_pyside_py"
            min_pyside = min_py / "lib" / "python3.13" / "site-packages" / "PySide6"
            (min_pyside / "Qt" / "lib").mkdir(parents=True)
            (min_pyside / "Qt" / "lib" / "libQt6Core.so.6").write_bytes(b"c")
            (min_pyside / "QtCore.abi3.so").write_bytes(b"core")
            min_stats = linux_appimage_runtime.prune_bundled_runtime(
                min_py,
                ldd_fn=lambda _b, _d: [
                    ("libQt6Core.so.6", min_pyside / "Qt" / "lib" / "libQt6Core.so.6")
                ],
            )
            self.assertEqual(min_stats.kept_qt_libs, 1)
            self.assertEqual(
                linux_appimage_runtime.bundle_qt_system_libs(
                    appdir, python_root=min_py, ldd_fn=lambda _b, _d: []
                ),
                [],
            )
            # plugins/ dir present without platforms/ subdir covers missing platforms branch.
            (min_pyside / "Qt" / "plugins" / "imageformats").mkdir(parents=True)
            linux_appimage_runtime.prune_bundled_runtime(
                min_py,
                ldd_fn=lambda _b, _d: [
                    ("libQt6Core.so.6", min_pyside / "Qt" / "lib" / "libQt6Core.so.6")
                ],
            )

            # Graceful fallback when ldd fails or PySide6/Qt/lib is absent.
            def _boom(
                _b: pathlib.Path, _d: object
            ) -> list[tuple[str, pathlib.Path | None]]:
                raise RuntimeError("ldd unavailable")

            stats_err = linux_appimage_runtime.prune_bundled_runtime(
                py_root, ldd_fn=_boom
            )
            self.assertEqual(stats_err.kept_qt_libs, 2)
            self.assertEqual(
                linux_appimage_runtime.bundle_qt_system_libs(
                    appdir, python_root=py_root, ldd_fn=_boom
                ),
                [],
            )

            empty_py = tmp_p / "empty_py"
            (empty_py / "lib").mkdir(parents=True)
            self.assertEqual(
                linux_appimage_runtime.prune_bundled_runtime(empty_py).kept_qt_libs, 0
            )
            self.assertEqual(
                linux_appimage_runtime.bundle_qt_system_libs(
                    appdir, python_root=empty_py
                ),
                [],
            )
            # PySide6 without Qt/lib returns 0 cleanly.
            no_qtlib = tmp_p / "no_qtlib"
            (no_qtlib / "lib" / "python3.13" / "site-packages" / "PySide6").mkdir(
                parents=True
            )
            self.assertEqual(
                linux_appimage_runtime.prune_bundled_runtime(no_qtlib).kept_qt_libs, 0
            )
            self.assertEqual(
                linux_appimage_runtime.bundle_qt_system_libs(
                    appdir, python_root=no_qtlib
                ),
                [],
            )

    def test_stage_bundled_python_runtime_success_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            appdir = tmp_p / "AppDir"
            appdir.mkdir()
            uv_bin = tmp_p / "uv"
            uv_bin.write_bytes(b"uv")
            whl = tmp_p / "stepcovnet-2.1.0-py3-none-any.whl"
            whl.write_bytes(b"whl")
            req = tmp_p / "requirements-desktop.txt"
            req.write_text("torch\n", encoding="utf-8")

            with self.assertRaisesRegex(FileNotFoundError, "Missing wheel"):
                linux_appimage_runtime.stage_bundled_python_runtime(
                    appdir=appdir,
                    uv_bin=uv_bin,
                    python_version="3.13",
                    wheel_path=tmp_p / "missing.whl",
                    requirements_path=req,
                )

            observed_cmds: list[list[str]] = []

            def _fake_run(
                cmd: list[str], **kw: object
            ) -> subprocess.CompletedProcess[str]:
                observed_cmds.append(list(cmd))
                env = kw.get("env")
                assert isinstance(env, dict)
                if len(cmd) >= 3 and cmd[1:3] == ["python", "install"]:
                    install_dir = pathlib.Path(env["UV_PYTHON_INSTALL_DIR"])
                    (install_dir / ".lock").write_text("lock", encoding="utf-8")
                    (install_dir / "empty_dir").mkdir(parents=True)
                    py_tree = install_dir / "cpython-3.13.14-linux"
                    (py_tree / "bin").mkdir(parents=True)
                    (py_tree / "bin" / "python3").write_bytes(b"py3")
                    (py_tree / "lib" / "python3.13" / "site-packages").mkdir(
                        parents=True
                    )
                    (py_tree / "lib" / "python3.13" / "EXTERNALLY-MANAGED").write_text(
                        "managed\n", encoding="utf-8"
                    )
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="ok", stderr=""
                )

            # Pre-create stale usr/python to cover replacement branch.
            (appdir / "usr" / "python").mkdir(parents=True)
            with mock.patch.object(
                linux_appimage_runtime.subprocess,
                "run",
                side_effect=_fake_run,
                autospec=True,
            ):
                py_dst = linux_appimage_runtime.stage_bundled_python_runtime(
                    appdir=appdir,
                    uv_bin=uv_bin,
                    python_version="3.13",
                    wheel_path=whl,
                    requirements_path=req,
                    prune=True,
                )
            self.assertEqual(py_dst, appdir / "usr" / "python")
            self.assertTrue((py_dst / "bin" / "python3").is_file())
            self.assertFalse(
                (py_dst / "lib" / "python3.13" / "EXTERNALLY-MANAGED").exists()
            )
            self.assertEqual(len(observed_cmds), 4)
            self.assertEqual(observed_cmds[0][1:4], ["python", "install", "3.13"])
            self.assertIn("--break-system-packages", observed_cmds[1])
            self.assertIn("--torch-backend", observed_cmds[1])
            self.assertIn("--break-system-packages", observed_cmds[2])
            self.assertIn("--no-deps", observed_cmds[2])
            self.assertIn("compileall", observed_cmds[3])

            # prune=False and absent site-packages skips pruning & compileall cleanly.
            def _fake_run_no_sp(
                cmd: list[str], **kw: object
            ) -> subprocess.CompletedProcess[str]:
                env = kw.get("env")
                assert isinstance(env, dict)
                if len(cmd) >= 3 and cmd[1:3] == ["python", "install"]:
                    install_dir = pathlib.Path(env["UV_PYTHON_INSTALL_DIR"])
                    py_tree = install_dir / "cpython-3.13.14-linux"
                    (py_tree / "bin").mkdir(parents=True)
                    (py_tree / "bin" / "python3").write_bytes(b"py3")
                    (py_tree / "lib").mkdir(parents=True)
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="ok", stderr=""
                )

            with mock.patch.object(
                linux_appimage_runtime.subprocess,
                "run",
                side_effect=_fake_run_no_sp,
                autospec=True,
            ):
                py_nosp = linux_appimage_runtime.stage_bundled_python_runtime(
                    appdir=tmp_p / "AppDirNoSp",
                    uv_bin=uv_bin,
                    python_version="3.13",
                    wheel_path=whl,
                    requirements_path=req,
                    prune=False,
                )
            self.assertTrue((py_nosp / "bin" / "python3").is_file())

            # Empty python install dir raises RuntimeError.
            with (
                mock.patch.object(
                    linux_appimage_runtime.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        args=[], returncode=0, stdout="", stderr=""
                    ),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "did not produce a Python tree"),
            ):
                linux_appimage_runtime.stage_bundled_python_runtime(
                    appdir=appdir,
                    uv_bin=uv_bin,
                    python_version="3.13",
                    wheel_path=whl,
                    requirements_path=req,
                    prune=False,
                )

            # Non-zero subprocess exit raises RuntimeError.
            with (
                mock.patch.object(
                    linux_appimage_runtime.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        args=[], returncode=2, stdout="", stderr="boom"
                    ),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "failed \\(exit 2\\)"),
            ):
                linux_appimage_runtime.stage_bundled_python_runtime(
                    appdir=appdir,
                    uv_bin=uv_bin,
                    python_version="3.13",
                    wheel_path=whl,
                    requirements_path=req,
                )

            # Disallowed AGPL package in requirements fails before invoking uv.
            bad_req = tmp_p / "requirements-bad.txt"
            bad_req.write_text("torch\nomar-rq\n", encoding="utf-8")
            with (
                mock.patch.object(
                    linux_appimage_runtime.subprocess,
                    "run",
                    autospec=True,
                ) as m_bad_run,
                self.assertRaisesRegex(ValueError, "omar-rq"),
            ):
                linux_appimage_runtime.stage_bundled_python_runtime(
                    appdir=appdir,
                    uv_bin=uv_bin,
                    python_version="3.13",
                    wheel_path=whl,
                    requirements_path=bad_req,
                )
            m_bad_run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
