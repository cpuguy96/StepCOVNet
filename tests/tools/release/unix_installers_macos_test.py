from __future__ import annotations

import pathlib
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest import mock

from tools.release import unix_installers, unix_installers_macos


def _make_png(width: int, height: int, *, chunk_type: bytes = b"IHDR") -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", len(ihdr))
        + chunk_type
        + ihdr
        + b"0000"
    )


class UnixInstallersMacosTest(unittest.TestCase):
    def test_facade_identity_icns_validation_and_templates(self) -> None:
        self.assertIs(
            unix_installers.build_icns_from_png,
            unix_installers_macos.build_icns_from_png,
        )
        self.assertIs(
            unix_installers.render_macos_info_plist,
            unix_installers_macos.render_macos_info_plist,
        )
        self.assertIs(
            unix_installers.render_macos_app_launcher,
            unix_installers_macos.render_macos_app_launcher,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            valid_png = tmp_p / "icon.png"
            png_bytes = _make_png(512, 512)
            valid_png.write_bytes(png_bytes)
            icns_path = unix_installers_macos.build_icns_from_png(
                valid_png, tmp_p / "nested" / "AppIcon.icns"
            )
            raw = icns_path.read_bytes()
            self.assertEqual(raw[:4], b"icns")
            self.assertEqual(struct.unpack(">I", raw[4:8])[0], 16 + len(png_bytes))
            self.assertEqual(raw[8:12], b"ic09")
            self.assertEqual(struct.unpack(">I", raw[12:16])[0], 8 + len(png_bytes))
            self.assertEqual(raw[16:], png_bytes)

            with self.assertRaises(FileNotFoundError):
                unix_installers_macos.build_icns_from_png(
                    tmp_p / "missing.png", tmp_p / "x.icns"
                )
            for name, bad_data in (
                ("bad_magic.png", b"not-a-png-at-all-0123456789"),
                ("short.png", b"\x89PNG\r\n\x1a\nshort"),
                ("no_ihdr.png", _make_png(512, 512, chunk_type=b"IDAT")),
                ("wrong_dim.png", _make_png(256, 256)),
            ):
                bad_file = tmp_p / name
                bad_file.write_bytes(bad_data)
                with self.assertRaises(ValueError):
                    unix_installers_macos.build_icns_from_png(
                        bad_file, tmp_p / "x.icns"
                    )

        plist_stable = unix_installers_macos.render_macos_info_plist(
            version="2.1.0", has_icon=True
        )
        self.assertIn("<string>net.stepcov.desktop</string>", plist_stable)
        self.assertIn("<string>StepCOVNet</string>", plist_stable)
        self.assertIn("<key>CFBundleIconFile</key>", plist_stable)

        plist_nightly = unix_installers_macos.render_macos_info_plist(
            version="2.1.0", has_icon=False, channel="nightly"
        )
        self.assertIn("<string>net.stepcov.desktop.nightly</string>", plist_nightly)
        self.assertIn("<string>StepCOVNet Nightly</string>", plist_nightly)
        self.assertNotIn("CFBundleIconFile", plist_nightly)

        with self.assertRaises(ValueError):
            unix_installers_macos.render_macos_info_plist(
                version="2.1.0;rm", has_icon=False
            )

        stable_launcher = unix_installers_macos.render_macos_app_launcher(
            wheel_filename="stepcovnet-2.1.0-py3-none-any.whl",
            python_version="3.13",
            stamp_id="2.1.0_py3.13_abcd1234_req1234",
        )
        self.assertIn("Library/Application Support/StepCOVNet", stable_launcher)
        self.assertIn('EXPECTED_REQ="req1234"', stable_launcher)
        self.assertIn("stepcovnet-2.1.0-py3-none-any.whl", stable_launcher)

        nightly_launcher = unix_installers_macos.render_macos_app_launcher(
            wheel_filename="stepcovnet-2.1.0-py3-none-any.whl",
            python_version="3.13",
            stamp_id="legacy-stamp",
            channel="nightly",
        )
        self.assertIn(
            "Library/Application Support/StepCOVNet Nightly", nightly_launcher
        )
        self.assertIn('EXPECTED_REQ=""', nightly_launcher)

        with self.assertRaises(ValueError):
            unix_installers_macos.render_macos_app_launcher(
                wheel_filename="bad wheel.whl",
                python_version="3.13",
                stamp_id="stamp",
            )

        bash_bin = shutil.which("bash")
        if bash_bin:
            for script in (stable_launcher, nightly_launcher):
                res = subprocess.run(
                    [bash_bin, "-n"],
                    input=script,
                    text=True,
                    capture_output=True,
                    timeout=15.0,
                    check=False,
                )
                self.assertEqual(res.returncode, 0, msg=res.stderr)

    def test_resolve_dmg_builder_cmd_paths(self) -> None:
        dmg_root = pathlib.Path("/tmp/dmg_root")
        dmg_path = pathlib.Path("/tmp/StepCOVNet.dmg")

        hdiutil_cmd = unix_installers_macos.resolve_dmg_builder_cmd(
            "/usr/bin/hdiutil", dmg_root=dmg_root, dmg_path=dmg_path
        )
        self.assertEqual(
            hdiutil_cmd,
            [
                "/usr/bin/hdiutil",
                "create",
                "-volname",
                "StepCOVNet",
                "-srcfolder",
                str(dmg_root),
                "-ov",
                "-format",
                "UDZO",
                str(dmg_path),
            ],
        )

        explicit_xorriso = unix_installers_macos.resolve_dmg_builder_cmd(
            "/usr/bin/xorriso", dmg_root=dmg_root, dmg_path=dmg_path
        )
        self.assertEqual(
            explicit_xorriso,
            [
                "/usr/bin/xorriso",
                "-as",
                "mkisofs",
                "-V",
                "StepCOVNet",
                "-no-pad",
                "-hfsplus",
                "-r",
                "-J",
                "-o",
                str(dmg_path),
                str(dmg_root),
            ],
        )

        darwin_auto = unix_installers_macos.resolve_dmg_builder_cmd(
            None,
            dmg_root=dmg_root,
            dmg_path=dmg_path,
            volume_name="StepCOVNet Nightly",
            platform="darwin",
            which_fn=lambda name: "/usr/bin/hdiutil" if name == "hdiutil" else None,
        )
        self.assertIn("UDZO", darwin_auto)
        self.assertIn("StepCOVNet Nightly", darwin_auto)

        darwin_xorriso = unix_installers_macos.resolve_dmg_builder_cmd(
            None,
            dmg_root=dmg_root,
            dmg_path=dmg_path,
            platform="darwin",
            which_fn=lambda name: "/opt/bin/xorriso" if name == "xorriso" else None,
        )
        self.assertEqual(darwin_xorriso[0], "/opt/bin/xorriso")
        self.assertIn("-hfsplus", darwin_xorriso)

        linux_xorriso = unix_installers_macos.resolve_dmg_builder_cmd(
            None,
            dmg_root=dmg_root,
            dmg_path=dmg_path,
            platform="linux",
            which_fn=lambda name: "/usr/bin/xorriso" if name == "xorriso" else None,
        )
        self.assertEqual(linux_xorriso[:3], ["/usr/bin/xorriso", "-as", "mkisofs"])

        # Default platform=None & which_fn=None delegate to sys.platform & shutil.which
        with (
            mock.patch.object(unix_installers_macos.sys, "platform", "darwin"),
            mock.patch.object(
                unix_installers_macos.shutil,
                "which",
                side_effect=lambda name: (
                    "/usr/bin/hdiutil" if name == "hdiutil" else None
                ),
                autospec=True,
            ),
        ):
            default_cmd = unix_installers_macos.resolve_dmg_builder_cmd(
                None, dmg_root=dmg_root, dmg_path=dmg_path
            )
            self.assertEqual(default_cmd[0], "/usr/bin/hdiutil")

        with self.assertRaises(FileNotFoundError):
            unix_installers_macos.resolve_dmg_builder_cmd(
                None,
                dmg_root=dmg_root,
                dmg_path=dmg_path,
                platform="darwin",
                which_fn=lambda _name: None,
            )


if __name__ == "__main__":
    unittest.main()
