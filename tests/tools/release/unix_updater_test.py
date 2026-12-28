from __future__ import annotations

import pathlib
import subprocess
import tempfile
import unittest

from tools.release import unix_installers


class UnixInPlaceUpdaterTest(unittest.TestCase):
    def test_linux_appimage_and_macos_app_in_place_updates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            bundle = tmp_p / "bundle"
            data_dir = tmp_p / "data"
            fake_bin = tmp_p / "fake_bin"
            (bundle / "app").mkdir(parents=True)
            (bundle / "bin").mkdir(parents=True)
            fake_bin.mkdir(parents=True)

            apprun = bundle / "AppRun"
            apprun.write_text(
                unix_installers.render_linux_apprun(
                    wheel_filename="stepcovnet-2.2.0-py3-none-any.whl",
                    python_version="3.13",
                    stamp_id="2.2.0_py3.13_aaa_bbb",
                ),
                encoding="utf-8",
            )
            apprun.chmod(0o755)

            venv_py = data_dir / ".venv" / "bin" / "python"
            venv_py.parent.mkdir(parents=True)
            venv_py.write_text(
                '#!/usr/bin/env bash\necho "LINUX_GPU_LAUNCHED:$*"\n', encoding="utf-8"
            )
            venv_py.chmod(0o755)
            stamp_file = data_dir / ".venv" / ".stepcovnet-stamp"
            stamp_file.write_text("2.1.0_py3.13_oldwhl_bbb_auto\n", encoding="utf-8")

            # Bundled CPU python must NOT be selected when user already opted into GPU overlay.
            bundled_py = bundle / "usr" / "python" / "bin" / "python3"
            bundled_py.parent.mkdir(parents=True)
            bundled_py.write_text(
                "#!/usr/bin/env bash\necho WRONG_DOWNGRADED_TO_CPU\nexit 55\n",
                encoding="utf-8",
            )
            bundled_py.chmod(0o755)

            uv_log = tmp_p / "apprun_uv.log"
            fake_uv = bundle / "bin" / "uv"
            fake_uv.write_text(
                "#!/usr/bin/env bash\n"
                f'printf "%s\\n" "$*" >> "{uv_log}"\n'
                'if [[ "$1" == "venv" || "$1" == "python" ]]; then exit 88; fi\n'
                'if [[ "$*" == *" -r "* ]]; then exit 87; fi\n'
                "exit 0\n",
                encoding="utf-8",
            )
            fake_uv.chmod(0o755)

            env_headless = {
                "PATH": "/usr/bin:/bin",
                "HOME": str(tmp_p),
                "STEPCOVNET_APP_ROOT": str(data_dir),
            }
            res_gpu = subprocess.run(
                ["bash", str(apprun)],
                env=env_headless,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_gpu.returncode, 0, res_gpu.stderr)
            self.assertIn("LINUX_GPU_LAUNCHED:", res_gpu.stdout)
            self.assertEqual(
                stamp_file.read_text(encoding="utf-8").strip(),
                "2.2.0_py3.13_aaa_bbb_auto",
            )
            uv_lines = uv_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(uv_lines), 1)
            self.assertIn("--no-deps --force-reinstall", uv_lines[0])

            # Linux AppImage requirements-delta upgrade on GPU overlay runs incremental pip -r + wheel
            # with GUI progress/log (not silent wheel-only, and never calling venv --clear).
            uv_log.unlink()
            stamp_file.write_text("2.1.0_py3.13_oldwhl_oldreq_auto\n", encoding="utf-8")
            fake_uv.write_text(
                "#!/usr/bin/env bash\n"
                f'printf "%s\\n" "$*" >> "{uv_log}"\n'
                'if [[ "$1" == "venv" || "$1" == "python" ]]; then exit 88; fi\n'
                "exit 0\n",
                encoding="utf-8",
            )
            fake_uv.chmod(0o755)
            res_deps = subprocess.run(
                ["bash", str(apprun)],
                env=env_headless,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_deps.returncode, 0, res_deps.stderr)
            self.assertIn("Updating StepCOVNet", res_deps.stdout)
            deps_lines = uv_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(deps_lines), 2)
            self.assertIn("--torch-backend auto -r", deps_lines[0])
            self.assertIn("--no-deps --force-reinstall", deps_lines[1])

            # Explicit --reinstall with --cpu resets GPU overlay and launches bundled CPU offline.
            bundled_py.write_text(
                '#!/usr/bin/env bash\necho "LINUX_CPU_REINSTALL:$*"\n', encoding="utf-8"
            )
            bundled_py.chmod(0o755)
            res_cpu_re = subprocess.run(
                ["bash", str(apprun), "--reinstall", "--cpu"],
                env=env_headless,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_cpu_re.returncode, 0, res_cpu_re.stderr)
            self.assertIn("LINUX_CPU_REINSTALL:", res_cpu_re.stdout)
            self.assertFalse((data_dir / ".venv").exists())

            # macOS .app wheel-only upgrade applies offline without popping open Terminal.
            mac_root = tmp_p / "StepCOVNet.app"
            mac_bin = mac_root / "Contents" / "MacOS" / "StepCOVNet"
            mac_bundle = mac_root / "Contents" / "Resources" / "bundle"
            (mac_bundle / "app").mkdir(parents=True)
            (mac_bundle / "bin").mkdir(parents=True)
            mac_bin.parent.mkdir(parents=True)
            mac_bin.write_text(
                unix_installers.render_macos_app_launcher(
                    wheel_filename="stepcovnet-2.2.0-py3-none-any.whl",
                    python_version="3.13",
                    stamp_id="2.2.0_py3.13_aaa_bbb",
                ),
                encoding="utf-8",
            )
            mac_bin.chmod(0o755)
            mac_uv_log = tmp_p / "mac_uv.log"
            mac_uv = mac_bundle / "bin" / "uv"
            mac_uv.write_text(
                "#!/usr/bin/env bash\n"
                f'printf "%s\\n" "$*" >> "{mac_uv_log}"\n'
                'if [[ "$1" == "venv" || "$1" == "python" ]]; then exit 88; fi\n'
                "exit 0\n",
                encoding="utf-8",
            )
            mac_uv.chmod(0o755)
            mac_data = tmp_p / "mac_data"
            mac_py = mac_data / ".venv" / "bin" / "python"
            mac_py.parent.mkdir(parents=True)
            mac_py.write_text(
                '#!/usr/bin/env bash\necho "MAC_LAUNCHED:$*"\n', encoding="utf-8"
            )
            mac_py.chmod(0o755)
            (mac_data / ".venv" / ".stepcovnet-stamp").write_text(
                "2.1.0_py3.13_oldwhl_bbb_auto\n", encoding="utf-8"
            )
            fake_open = fake_bin / "open"
            fake_open.write_text("#!/usr/bin/env bash\nexit 77\n", encoding="utf-8")
            fake_open.chmod(0o755)
            res_mac = subprocess.run(
                ["bash", str(mac_bin)],
                env={
                    "PATH": f"{fake_bin}:/usr/bin:/bin",
                    "HOME": str(tmp_p),
                    "STEPCOVNET_APP_ROOT": str(mac_data),
                },
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_mac.returncode, 0, res_mac.stderr)
            self.assertIn("MAC_LAUNCHED:", res_mac.stdout)
            self.assertEqual(
                (mac_data / ".venv" / ".stepcovnet-stamp")
                .read_text(encoding="utf-8")
                .strip(),
                "2.2.0_py3.13_aaa_bbb_auto",
            )
            mac_lines = mac_uv_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(mac_lines), 1)
            self.assertIn("--no-deps --force-reinstall", mac_lines[0])


if __name__ == "__main__":
    unittest.main()
