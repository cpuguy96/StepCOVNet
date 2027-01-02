from __future__ import annotations

import pathlib
import unittest

from tools.release import (
    license_compliance,
    windows_installer,
    windows_installer_nsis,
)


class WindowsInstallerNsisTest(unittest.TestCase):
    def test_facade_identity_version_normalization_and_escaping(self) -> None:
        self.assertIs(
            windows_installer.normalize_win32_version,
            windows_installer_nsis.normalize_win32_version,
        )
        self.assertIs(
            windows_installer.render_windows_exe_launcher_nsi,
            windows_installer_nsis.render_windows_exe_launcher_nsi,
        )
        self.assertIs(
            windows_installer.render_windows_setup_nsi,
            windows_installer_nsis.render_windows_setup_nsi,
        )

        self.assertEqual(
            windows_installer_nsis.normalize_win32_version("2.1.0"), "2.1.0.0"
        )
        self.assertEqual(
            windows_installer_nsis.normalize_win32_version("2.1.3rc4"), "2.1.3.4"
        )
        self.assertEqual(windows_installer_nsis.normalize_win32_version("9"), "9.0.0.0")
        self.assertEqual(
            windows_installer_nsis.normalize_win32_version("70000.1"), "4464.1.0.0"
        )
        self.assertEqual(
            windows_installer_nsis.normalize_win32_version("1.2.3.4.5"), "1.2.3.4"
        )
        self.assertEqual(
            windows_installer_nsis.escape_nsis_str('a$b"c\r\nd'), 'a$$b$\\"cd'
        )

    def test_launcher_and_setup_nsi_variants_and_token_validation(self) -> None:
        out_exe = pathlib.Path("/tmp/out/StepCOVNet.exe")
        icon = pathlib.Path("/tmp/assets/$app.ico")

        standalone = windows_installer_nsis.render_windows_exe_launcher_nsi(
            version="2.1.0",
            stamp_id="2.1.0_py3.13_abcd1234",
            output_exe=out_exe,
            icon_path=icon,
        )
        self.assertIn('Name "StepCOVNet"', standalone)
        self.assertIn('Icon "/tmp/assets/$$app.ico"', standalone)
        self.assertIn('SetOutPath "$EXEDIR"', standalone)
        self.assertNotIn("STEPCOVNET_BUNDLE_ROOT", standalone)
        self.assertIn("CREATE_NO_WINDOW", standalone)

        msix_nightly = windows_installer_nsis.render_windows_exe_launcher_nsi(
            version="2.1.0",
            stamp_id="2.1.0_py3.13_abcd1234",
            output_exe=out_exe,
            icon_path=None,
            msix_mode=True,
            channel="nightly",
        )
        self.assertIn('Name "StepCOVNet Nightly"', msix_nightly)
        self.assertNotIn('Icon "', msix_nightly)
        self.assertIn("STEPCOVNET_BUNDLE_ROOT", msix_nightly)
        self.assertIn("$LOCALAPPDATA\\StepCOVNet Nightly", msix_nightly)
        self.assertIn('-BundleRoot "$EXEDIR\\."', msix_nightly)

        setup_stable = windows_installer_nsis.render_windows_setup_nsi(
            version="2.1.0",
            source_dir=pathlib.Path("/tmp/$stage"),
            output_exe=pathlib.Path("/tmp/$StepCOVNet-Setup.exe"),
            icon_path=icon,
        )
        self.assertIn('!define APP_NAME "StepCOVNet"', setup_stable)
        self.assertIn('File /r "/tmp/$$stage/*"', setup_stable)
        self.assertIn('OutFile "/tmp/$$StepCOVNet-Setup.exe"', setup_stable)
        self.assertIn('!define MUI_ICON "/tmp/assets/$$app.ico"', setup_stable)
        for lic_name in license_compliance.BUNDLED_LICENSE_FILES:
            self.assertIn(f'Delete "$INSTDIR\\{lic_name}"', setup_stable)

        setup_nightly = windows_installer_nsis.render_windows_setup_nsi(
            version="2.1.0",
            source_dir=pathlib.Path("/tmp/stage"),
            output_exe=pathlib.Path("/tmp/StepCOVNet-Setup.exe"),
            icon_path=None,
            channel="nightly",
        )
        self.assertIn('!define APP_NAME "StepCOVNet Nightly"', setup_nightly)
        self.assertNotIn("MUI_ICON", setup_nightly)

        with self.assertRaises(ValueError):
            windows_installer_nsis.render_windows_exe_launcher_nsi(
                version="bad;ver",
                stamp_id="ok",
                output_exe=out_exe,
            )
        with self.assertRaises(ValueError):
            windows_installer_nsis.render_windows_exe_launcher_nsi(
                version="2.1.0",
                stamp_id="bad stamp",
                output_exe=out_exe,
            )
        with self.assertRaises(ValueError):
            windows_installer_nsis.render_windows_setup_nsi(
                version="bad;ver",
                source_dir=pathlib.Path("/tmp/stage"),
                output_exe=out_exe,
            )


if __name__ == "__main__":
    unittest.main()
