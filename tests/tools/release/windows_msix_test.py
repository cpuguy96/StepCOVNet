from __future__ import annotations

import hashlib
import io
import pathlib
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from unittest import mock

from PIL import Image

from tests.tools.release.windows_signing_test import make_synthetic_pe
from tools.release import windows_msix, windows_msix_manifest


def _write_test_icon(path: pathlib.Path, size: int = 128) -> pathlib.Path:
    img = Image.new("RGBA", (size, size), (56, 189, 248, 255))
    img.save(path, format="PNG")
    return path


class WindowsMsixTest(unittest.TestCase):
    def test_version_identity_and_manifest_rendering(self) -> None:
        self.assertEqual(windows_msix.normalize_msix_version("2.1.0"), "2.1.0.0")
        self.assertEqual(windows_msix.normalize_msix_version("2.1.3rc4"), "2.1.3.0")
        self.assertEqual(windows_msix.normalize_msix_version("3"), "3.0.0.0")
        self.assertEqual(windows_msix.normalize_msix_version("1.2.3.9"), "1.2.3.0")
        with self.assertRaisesRegex(ValueError, "non-zero"):
            windows_msix.normalize_msix_version("0.0.0")
        with self.assertRaisesRegex(ValueError, "non-zero"):
            windows_msix.normalize_msix_version("dev")

        self.assertEqual(
            windows_msix.validate_msix_identity(
                package_name="12345.StepCOVNet",
                publisher="CN=11111111-2222-3333-4444-555555555555",
                publisher_display_name="StepCOVNet",
            ),
            (
                "12345.StepCOVNet",
                "CN=11111111-2222-3333-4444-555555555555",
                "StepCOVNet",
            ),
        )
        with self.assertRaisesRegex(ValueError, "Identity Name"):
            windows_msix.validate_msix_identity(
                package_name="bad name!",
                publisher="CN=StepCOVNet",
                publisher_display_name="StepCOVNet",
            )
        with self.assertRaisesRegex(ValueError, "Identity Publisher"):
            windows_msix.validate_msix_identity(
                package_name="StepCOVNet.Desktop",
                publisher="StepCOVNet",
                publisher_display_name="StepCOVNet",
            )
        with self.assertRaisesRegex(ValueError, "PublisherDisplayName"):
            windows_msix.validate_msix_identity(
                package_name="StepCOVNet.Desktop",
                publisher="CN=StepCOVNet",
                publisher_display_name="Line1\nLine2",
            )

        manifest_xml = windows_msix.render_appx_manifest(
            version="2.1.0",
            package_name="12345.StepCOVNet",
            publisher="CN=11111111-2222-3333-4444-555555555555",
            publisher_display_name="StepCOVNet & Co",
        )
        root = ET.fromstring(manifest_xml)
        ns = {
            "appx": "http://schemas.microsoft.com/appx/manifest/foundation/windows10",
            "uap": "http://schemas.microsoft.com/appx/manifest/uap/windows10",
            "rescap": "http://schemas.microsoft.com/appx/manifest/foundation/windows10/restrictedcapabilities",
        }
        identity = root.find("appx:Identity", ns)
        assert identity is not None
        self.assertEqual(identity.attrib["Name"], "12345.StepCOVNet")
        self.assertEqual(
            identity.attrib["Publisher"],
            "CN=11111111-2222-3333-4444-555555555555",
        )
        self.assertEqual(identity.attrib["Version"], "2.1.0.0")
        self.assertEqual(identity.attrib["ProcessorArchitecture"], "x64")

        pub_disp = root.find("appx:Properties/appx:PublisherDisplayName", ns)
        assert pub_disp is not None
        self.assertEqual(pub_disp.text, "StepCOVNet & Co")

        app_el = root.find("appx:Applications/appx:Application", ns)
        assert app_el is not None
        self.assertEqual(app_el.attrib["Executable"], "StepCOVNet.exe")
        self.assertEqual(app_el.attrib["EntryPoint"], "Windows.FullTrustApplication")

        cap = root.find("appx:Capabilities/rescap:Capability", ns)
        assert cap is not None
        self.assertEqual(cap.attrib["Name"], "runFullTrust")

        pri_root = ET.fromstring(windows_msix.render_pri_config())
        idx_el = pri_root.find("index")
        assert idx_el is not None
        self.assertEqual(idx_el.attrib["startIndexAt"], "")

    def test_generate_visual_assets_and_stage_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            icon_png = _write_test_icon(tmp_p / "icon.png")
            assets_dir = tmp_p / "Assets"

            with self.assertRaises(FileNotFoundError):
                windows_msix.generate_msix_visual_assets(
                    tmp_p / "missing.png", assets_dir
                )

            with (
                mock.patch.object(
                    windows_msix_manifest.importlib,
                    "import_module",
                    side_effect=ImportError("no PIL"),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "Pillow is required"),
            ):
                windows_msix.generate_msix_visual_assets(icon_png, assets_dir)

            written = windows_msix.generate_msix_visual_assets(icon_png, assets_dir)
            self.assertGreaterEqual(len(written), 22)
            with Image.open(assets_dir / "StoreLogo.scale-100.png") as im:
                self.assertEqual(im.size, (50, 50))
            with Image.open(
                assets_dir / "Square44x44Logo.targetsize-48_altform-unplated.png"
            ) as im:
                self.assertEqual(im.size, (48, 48))
            with Image.open(assets_dir / "Wide310x150Logo.scale-100.png") as im:
                self.assertEqual(im.size, (310, 150))
            with Image.open(assets_dir / "Wide310x150Logo.scale-200.png") as im:
                self.assertEqual(im.size, (620, 300))

            staging = tmp_p / "staging"
            (staging / "app").mkdir(parents=True)
            (staging / "app" / "bundle_manifest.json").write_text(
                '{"version":"2.1.0"}', encoding="utf-8"
            )
            (staging / "app" / "requirements-desktop.txt").write_text(
                "torch\nPillow\n", encoding="utf-8"
            )
            for lic_name in (
                "LICENSE",
                "NOTICE",
                "LICENSE-WEIGHTS",
                "THIRD_PARTY_LICENSES.md",
            ):
                (staging / lic_name).write_text(f"{lic_name}\n", encoding="utf-8")
            launcher = tmp_p / "StepCOVNet.exe"
            launcher.write_bytes(make_synthetic_pe(signed=False))
            layout = tmp_p / "layout"
            layout.mkdir()
            (layout / "stale.txt").write_text("old", encoding="utf-8")

            staged = windows_msix.stage_msix_layout(
                staging_dir=staging,
                launcher_exe=launcher,
                icon_png=icon_png,
                layout_dir=layout,
                version="2.1.0",
            )
            self.assertEqual(staged, layout.resolve())
            self.assertFalse((layout / "stale.txt").exists())
            self.assertTrue((layout / "StepCOVNet.exe").is_file())
            self.assertTrue((layout / "AppxManifest.xml").is_file())
            self.assertTrue((layout / "Assets" / "StoreLogo.scale-100.png").is_file())
            self.assertTrue((layout / "app" / "bundle_manifest.json").is_file())

            with self.assertRaises(FileNotFoundError):
                windows_msix.stage_msix_layout(
                    staging_dir=tmp_p / "missing_stage",
                    launcher_exe=launcher,
                    icon_png=icon_png,
                    layout_dir=layout,
                    version="2.1.0",
                )
            with self.assertRaises(FileNotFoundError):
                windows_msix.stage_msix_layout(
                    staging_dir=staging,
                    launcher_exe=tmp_p / "missing.exe",
                    icon_png=icon_png,
                    layout_dir=layout,
                    version="2.1.0",
                )
            bad_launcher = tmp_p / "bad.exe"
            bad_launcher.write_bytes(b"NOPE")
            with self.assertRaisesRegex(RuntimeError, "Win32 PE"):
                windows_msix.stage_msix_layout(
                    staging_dir=staging,
                    launcher_exe=bad_launcher,
                    icon_png=icon_png,
                    layout_dir=layout,
                    version="2.1.0",
                )

            # Disallowed AGPL requirement in staged requirements fails MSIX staging.
            bad_req_staging = tmp_p / "bad_req_staging"
            (bad_req_staging / "app").mkdir(parents=True)
            (bad_req_staging / "app" / "requirements-desktop.txt").write_text(
                "torch\nomar-rq\n", encoding="utf-8"
            )
            for lic_name in (
                "LICENSE",
                "NOTICE",
                "LICENSE-WEIGHTS",
                "THIRD_PARTY_LICENSES.md",
            ):
                (bad_req_staging / lic_name).write_text(
                    f"{lic_name}\n", encoding="utf-8"
                )
            with self.assertRaisesRegex(ValueError, "omar-rq"):
                windows_msix.stage_msix_layout(
                    staging_dir=bad_req_staging,
                    launcher_exe=launcher,
                    icon_png=icon_png,
                    layout_dir=layout,
                    version="2.1.0",
                )

            # Missing legal file fails MSIX staging.
            no_lic_staging = tmp_p / "no_lic_staging"
            (no_lic_staging / "app").mkdir(parents=True)
            with self.assertRaisesRegex(FileNotFoundError, "missing required license"):
                windows_msix.stage_msix_layout(
                    staging_dir=no_lic_staging,
                    launcher_exe=launcher,
                    icon_png=icon_png,
                    layout_dir=layout,
                    version="2.1.0",
                )

    def test_find_sdk_tool_and_validate_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            explicit = tmp_p / "makeappx.exe"
            explicit.write_bytes(b"MZ")
            self.assertEqual(
                windows_msix.find_windows_sdk_tool(
                    "makeappx.exe", explicit_path=str(explicit)
                ),
                str(explicit.resolve()),
            )
            with self.assertRaises(FileNotFoundError):
                windows_msix.find_windows_sdk_tool(
                    "makeappx.exe", explicit_path=str(tmp_p / "nope.exe")
                )

            with mock.patch.object(
                windows_msix.shutil,
                "which",
                return_value="/sdk/makeappx.exe",
                autospec=True,
            ):
                self.assertEqual(
                    windows_msix.find_windows_sdk_tool("makeappx.exe"),
                    "/sdk/makeappx.exe",
                )

            kits_root = tmp_p / "WindowsKits"
            (kits_root / "10.0.19041.0" / "x64").mkdir(parents=True)
            (kits_root / "10.0.19041.0" / "x64" / "makeappx.exe").write_bytes(b"MZ")
            (kits_root / "10.0.26100.0" / "x64").mkdir(parents=True)
            newest = kits_root / "10.0.26100.0" / "x64" / "makeappx.exe"
            newest.write_bytes(b"MZ")
            (kits_root / "not-a-version").mkdir()
            (kits_root / "10.0.29999.0" / "x64").mkdir(parents=True)
            with mock.patch.object(
                windows_msix.shutil, "which", return_value=None, autospec=True
            ):
                self.assertEqual(
                    windows_msix.find_windows_sdk_tool(
                        "makeappx.exe", kits_bin_root=kits_root
                    ),
                    str(newest),
                )
                with self.assertRaises(FileNotFoundError):
                    windows_msix.find_windows_sdk_tool(
                        "missing.exe", kits_bin_root=kits_root
                    )
                with self.assertRaises(FileNotFoundError):
                    windows_msix.find_windows_sdk_tool(
                        "makeappx.exe", kits_bin_root=tmp_p / "absent_kits"
                    )

            not_zip = tmp_p / "bad.msix"
            not_zip.write_bytes(b"not a zip")
            with self.assertRaisesRegex(RuntimeError, "valid MSIX archive"):
                windows_msix.validate_msix_archive(not_zip)

            incomplete = tmp_p / "incomplete.msix"
            with zipfile.ZipFile(incomplete, "w") as zf:
                zf.writestr("AppxManifest.xml", "<Package/>")
            with self.assertRaisesRegex(RuntimeError, "missing required entries"):
                windows_msix.validate_msix_archive(incomplete)

    def test_build_windows_msix_with_makepri_fallback_errors_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            staging = tmp_p / "staging"
            (staging / "app").mkdir(parents=True)
            (staging / "app" / "bundle_manifest.json").write_text(
                '{"version":"2.1.0"}', encoding="utf-8"
            )
            (staging / "app" / "requirements-desktop.txt").write_text(
                "torch\nPillow\n", encoding="utf-8"
            )
            for lic_name in (
                "LICENSE",
                "NOTICE",
                "LICENSE-WEIGHTS",
                "THIRD_PARTY_LICENSES.md",
            ):
                (staging / lic_name).write_text(f"{lic_name}\n", encoding="utf-8")
            launcher = tmp_p / "StepCOVNet.exe"
            launcher.write_bytes(make_synthetic_pe(signed=False))
            icon_png = _write_test_icon(tmp_p / "icon.png")
            makeappx_bin = tmp_p / "makeappx.exe"
            makeappx_bin.write_bytes(b"MZ")
            makepri_bin = tmp_p / "makepri.exe"
            makepri_bin.write_bytes(b"MZ")
            out_dir = tmp_p / "dist"
            seen_cmds: list[list[str]] = []

            def _fake_sdk(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                seen_cmds.append(list(cmd))
                exe_name = pathlib.Path(cmd[0]).name.lower()
                if exe_name == "makepri.exe":
                    if cmd[1] == "new":
                        pr = pathlib.Path(cmd[cmd.index("/pr") + 1])
                        self.assertEqual(
                            [p.name for p in pr.iterdir()],
                            ["Assets"],
                        )
                        cf = pathlib.Path(cmd[cmd.index("/cf") + 1])
                        self.assertIn('startIndexAt=""', cf.read_text("utf-8"))
                        of = pathlib.Path(cmd[cmd.index("/of") + 1])
                        of.write_bytes(b"mrm_pri2")
                elif exe_name == "makeappx.exe":
                    layout = pathlib.Path(cmd[cmd.index("/d") + 1])
                    msix_out = pathlib.Path(cmd[cmd.index("/p") + 1])
                    with zipfile.ZipFile(msix_out, "w") as zf:
                        for item in sorted(layout.rglob("*")):
                            if item.is_file():
                                zf.write(item, item.relative_to(layout).as_posix())
                        zf.writestr("AppxBlockMap.xml", "<BlockMap/>")
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="ok", stderr=""
                )

            with mock.patch.object(
                windows_msix.subprocess,
                "run",
                side_effect=_fake_sdk,
                autospec=True,
            ):
                res = windows_msix.build_windows_msix(
                    staging_dir=staging,
                    launcher_exe=launcher,
                    icon_png=icon_png,
                    output_dir=out_dir,
                    version="2.1.0",
                    makeappx_bin=str(makeappx_bin),
                    makepri_bin=str(makepri_bin),
                )

            self.assertEqual(len(seen_cmds), 2)
            self.assertEqual(seen_cmds[0][1], "new")
            self.assertEqual(seen_cmds[1][1], "pack")
            self.assertEqual(res.msix_path.name, "StepCOVNet-2.1.0-windows-x64.msix")
            expected_sha = hashlib.sha256(res.msix_path.read_bytes()).hexdigest()
            self.assertEqual(res.msix_sha256, expected_sha)
            self.assertIn(expected_sha, res.sha256_path.read_text(encoding="utf-8"))
            with zipfile.ZipFile(res.msix_path) as zf:
                names = set(zf.namelist())
                self.assertIn("resources.pri", names)
                self.assertIn("AppxManifest.xml", names)
                self.assertIn("AppxBlockMap.xml", names)
                self.assertNotIn("priconfig.xml", names)

            # Without makepri on PATH/SDK, build succeeds cleanly skipping PRI generation.
            seen_cmds.clear()
            with (
                mock.patch.object(
                    windows_msix,
                    "find_windows_sdk_tool",
                    side_effect=[str(makeappx_bin), FileNotFoundError("no makepri")],
                    autospec=True,
                ),
                mock.patch.object(
                    windows_msix.subprocess,
                    "run",
                    side_effect=_fake_sdk,
                    autospec=True,
                ),
            ):
                res_no_pri = windows_msix.build_windows_msix(
                    staging_dir=staging,
                    launcher_exe=launcher,
                    icon_png=icon_png,
                    output_dir=out_dir,
                    version="2.1.0",
                )
            self.assertEqual(len(seen_cmds), 1)
            self.assertEqual(seen_cmds[0][1], "pack")
            self.assertTrue(res_no_pri.msix_path.is_file())

            # Auto-discovery path when makepri is found.
            seen_cmds.clear()
            with (
                mock.patch.object(
                    windows_msix,
                    "find_windows_sdk_tool",
                    side_effect=[str(makeappx_bin), str(makepri_bin)],
                    autospec=True,
                ),
                mock.patch.object(
                    windows_msix.subprocess,
                    "run",
                    side_effect=_fake_sdk,
                    autospec=True,
                ),
            ):
                windows_msix.build_windows_msix(
                    staging_dir=staging,
                    launcher_exe=launcher,
                    icon_png=icon_png,
                    output_dir=out_dir,
                    version="2.1.0",
                )
            self.assertEqual(len(seen_cmds), 2)

            # Non-zero SDK exit raises RuntimeError.
            with (
                mock.patch.object(
                    windows_msix.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        args=[], returncode=1, stdout="", stderr="bad manifest"
                    ),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "makepri new failed"),
            ):
                windows_msix.build_windows_msix(
                    staging_dir=staging,
                    launcher_exe=launcher,
                    icon_png=icon_png,
                    output_dir=out_dir,
                    version="2.1.0",
                    makeappx_bin=str(makeappx_bin),
                    makepri_bin=str(makepri_bin),
                )

            # Exercise CLI --stage-only and full build modes.
            stdout = io.StringIO()
            stage_out = tmp_p / "cli_stage"
            with mock.patch("sys.stdout", stdout):
                rc_stage = windows_msix.main(
                    [
                        "--staging-dir",
                        str(staging),
                        "--launcher-exe",
                        str(launcher),
                        "--icon-png",
                        str(icon_png),
                        "--output-dir",
                        str(stage_out),
                        "--version",
                        "2.1.0",
                        "--display-name",
                        "StepCOVNet Studio",
                        "--stage-only",
                    ]
                )
            self.assertEqual(rc_stage, 0)
            self.assertTrue((stage_out / "AppxManifest.xml").is_file())
            self.assertIn(
                "<DisplayName>StepCOVNet Studio</DisplayName>",
                (stage_out / "AppxManifest.xml").read_text(encoding="utf-8"),
            )
            self.assertIn("Staged MSIX layout", stdout.getvalue())

            stdout_build = io.StringIO()
            with (
                mock.patch.object(
                    windows_msix.subprocess,
                    "run",
                    side_effect=_fake_sdk,
                    autospec=True,
                ),
                mock.patch("sys.stdout", stdout_build),
            ):
                rc_build = windows_msix.main(
                    [
                        "--staging-dir",
                        str(staging),
                        "--launcher-exe",
                        str(launcher),
                        "--icon-png",
                        str(icon_png),
                        "--output-dir",
                        str(out_dir),
                        "--version",
                        "2.1.0",
                        "--makeappx",
                        str(makeappx_bin),
                        "--makepri",
                        str(makepri_bin),
                    ]
                )
            self.assertEqual(rc_build, 0)
            self.assertIn("StepCOVNet-2.1.0-windows-x64.msix", stdout_build.getvalue())

            # Unmocked CLI --help subprocess smoke check.
            proc = subprocess.run(
                [sys.executable, "-m", "tools.release.windows_msix", "--help"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("--stage-only", proc.stdout)


if __name__ == "__main__":
    unittest.main()
