from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

from tools.release import unix_installers, unix_installers_linux


class UnixInstallersLinuxTest(unittest.TestCase):
    def test_facade_identity_templates_and_token_validation(self) -> None:
        self.assertIs(
            unix_installers.render_linux_desktop_entry,
            unix_installers_linux.render_linux_desktop_entry,
        )
        self.assertIs(
            unix_installers.render_linux_apprun,
            unix_installers_linux.render_linux_apprun,
        )

        stable_desktop = unix_installers_linux.render_linux_desktop_entry(
            version="2.1.0"
        )
        self.assertIn("Name=StepCOVNet\n", stable_desktop)
        self.assertIn("X-AppImage-Version=2.1.0\n", stable_desktop)

        nightly_desktop = unix_installers_linux.render_linux_desktop_entry(
            version="2.1.0", channel="nightly"
        )
        self.assertIn("Name=StepCOVNet Nightly\n", nightly_desktop)

        stable_apprun = unix_installers_linux.render_linux_apprun(
            wheel_filename="stepcovnet-2.1.0-py3-none-any.whl",
            python_version="3.13",
            stamp_id="2.1.0_py3.13_abcd1234_req1234",
        )
        self.assertTrue(stable_apprun.startswith("#!/usr/bin/env bash\n"))
        self.assertIn("XDG_DATA_HOME:-$HOME/.local/share}/StepCOVNet", stable_apprun)
        self.assertIn('EXPECTED_REQ="req1234"', stable_apprun)

        nightly_apprun = unix_installers_linux.render_linux_apprun(
            wheel_filename="stepcovnet-2.1.0-py3-none-any.whl",
            python_version="3.13",
            stamp_id="legacy-stamp",
            channel="nightly",
        )
        self.assertIn(
            "XDG_DATA_HOME:-$HOME/.local/share}/StepCOVNet Nightly", nightly_apprun
        )
        self.assertIn('EXPECTED_REQ=""', nightly_apprun)

        with self.assertRaises(ValueError):
            unix_installers_linux.render_linux_desktop_entry(version="bad;ver")
        with self.assertRaises(ValueError):
            unix_installers_linux.render_linux_apprun(
                wheel_filename="bad;wheel.whl",
                python_version="3.13",
                stamp_id="stamp",
            )
        with self.assertRaises(ValueError):
            unix_installers_linux.render_linux_apprun(
                wheel_filename="ok.whl",
                python_version="3.13;echo",
                stamp_id="stamp",
            )
        with self.assertRaises(ValueError):
            unix_installers_linux.render_linux_apprun(
                wheel_filename="ok.whl",
                python_version="3.13",
                stamp_id="bad stamp",
            )

        bash_bin = shutil.which("bash")
        if bash_bin:
            for script in (stable_apprun, nightly_apprun):
                res = subprocess.run(
                    [bash_bin, "-n"],
                    input=script,
                    text=True,
                    capture_output=True,
                    timeout=15.0,
                    check=False,
                )
                self.assertEqual(res.returncode, 0, msg=res.stderr)

    def test_apprun_bundled_fast_path_gpu_overlay_and_zenity_error(self) -> None:
        bash_bin = shutil.which("bash")
        if not bash_bin:
            self.skipTest("bash not available on this host")

        script = unix_installers_linux.render_linux_apprun(
            wheel_filename="stepcovnet-2.1.0-py3-none-any.whl",
            python_version="3.13",
            stamp_id="2.1.0_py3.13_abcd1234_req1234",
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            appdir = tmp_p / "AppDir"
            data_dir = tmp_p / "data"
            (appdir / "app").mkdir(parents=True)
            (appdir / "bin").mkdir(parents=True)
            (appdir / "usr" / "python" / "bin").mkdir(parents=True)
            (appdir / "app" / "requirements-desktop.txt").write_text("", "utf-8")
            (appdir / "app" / "stepcovnet-2.1.0-py3-none-any.whl").write_text(
                "", "utf-8"
            )

            apprun = appdir / "AppRun"
            apprun.write_text(script, encoding="utf-8")
            apprun.chmod(0o755)

            launch_log = tmp_p / "launch.log"
            bundled_py = appdir / "usr" / "python" / "bin" / "python3"
            bundled_py.write_text(
                "#!/usr/bin/env bash\n"
                f'printf "BUNDLED:%s:%s:%s\\n" '
                '"${PYTHONHOME:-unset}" "${PYTHONPATH:-unset}" "$*" '
                f'>> "{launch_log}"\n',
                encoding="utf-8",
            )
            bundled_py.chmod(0o755)

            uv_log = tmp_p / "uv.log"
            uv_stub = appdir / "bin" / "uv"
            uv_stub.write_text(
                "#!/usr/bin/env bash\n"
                f'printf "UV:%s\\n" "$*" >> "{uv_log}"\n'
                'if [[ "$1" == "venv" ]]; then\n'
                '  mkdir -p "$2/bin"\n'
                '  cat > "$2/bin/python" <<EOF\n'
                "#!/usr/bin/env bash\n"
                f'printf "VENV:%s\\n" "\\$*" >> "{launch_log}"\n'
                "EOF\n"
                '  chmod +x "$2/bin/python"\n'
                "fi\n"
                'if [[ "${FAKE_UV_FAIL:-0}" == "1" ]]; then exit 7; fi\n',
                encoding="utf-8",
            )
            uv_stub.chmod(0o755)

            env = dict(os.environ)
            env.pop("DISPLAY", None)
            env.pop("WAYLAND_DISPLAY", None)
            env.pop("STEPCOVNET_TORCH_BACKEND", None)
            env["APPDIR"] = str(appdir)
            env["STEPCOVNET_APP_ROOT"] = str(data_dir)
            env["PYTHONHOME"] = "/should/be/unset"
            env["PYTHONPATH"] = "/should/be/unset"

            # 1. Bundled Python fast path unsets PYTHONHOME/PYTHONPATH & forwards args
            res_fast = subprocess.run(
                [bash_bin, str(apprun), "--port", "9001"],
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            self.assertEqual(res_fast.returncode, 0, msg=res_fast.stderr)
            self.assertIn(
                f"BUNDLED:unset:unset:-m stepcovnet.desktop.launch "
                f"--app-root {data_dir} --port 9001",
                launch_log.read_text(encoding="utf-8"),
            )

            # 2. --gpu creates overlay venv, runs uv with auto backend, prunes uv_cache
            (data_dir / "cache" / "uv_cache").mkdir(parents=True, exist_ok=True)
            res_gpu = subprocess.run(
                [bash_bin, str(apprun), "--gpu"],
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            self.assertEqual(res_gpu.returncode, 0, msg=res_gpu.stderr)
            self.assertIn(
                f"VENV:-m stepcovnet.desktop.launch --app-root {data_dir}",
                launch_log.read_text(encoding="utf-8"),
            )
            self.assertIn("--torch-backend auto", uv_log.read_text(encoding="utf-8"))
            self.assertFalse((data_dir / "cache" / "uv_cache").exists())

            # 3. --cpu --reinstall returns to bundled Python and removes overlay venv
            res_re = subprocess.run(
                [bash_bin, str(apprun), "--cpu", "--reinstall"],
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            self.assertEqual(res_re.returncode, 0, msg=res_re.stderr)
            self.assertFalse((data_dir / ".venv").exists())
            bundled_lines = [
                line
                for line in launch_log.read_text(encoding="utf-8").splitlines()
                if line.startswith("BUNDLED:")
            ]
            self.assertEqual(len(bundled_lines), 2)

            # 4. Headless GUI zenity failure logs --progress & --error and exits 7
            stub_bin = tmp_p / "stub_bin"
            stub_bin.mkdir()
            zenity_log = tmp_p / "zenity.log"
            zenity = stub_bin / "zenity"
            zenity.write_text(
                "#!/usr/bin/env bash\n"
                f'printf "ZENITY:%s\\n" "$*" >> "{zenity_log}"\n'
                'if [[ "${1:-}" == "--progress" ]]; then cat > /dev/null; fi\n'
                "exit 0\n",
                encoding="utf-8",
            )
            zenity.chmod(0o755)
            gui_env = dict(env)
            gui_env["PATH"] = f"{stub_bin}:{env.get('PATH', '')}"
            gui_env["DISPLAY"] = ":99"
            gui_env["FAKE_UV_FAIL"] = "1"
            res_err = subprocess.run(
                [bash_bin, str(apprun), "--gpu"],
                env=gui_env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            self.assertEqual(res_err.returncode, 7)
            zenity_calls = zenity_log.read_text(encoding="utf-8")
            self.assertIn("--progress", zenity_calls)
            self.assertIn("--error", zenity_calls)
            self.assertIn("exit 7", zenity_calls)


if __name__ == "__main__":
    unittest.main()
