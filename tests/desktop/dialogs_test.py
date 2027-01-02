from __future__ import annotations

import json
import subprocess
import threading
import unittest
from unittest import mock

from stepcovnet.desktop import dialogs as desktop_dialogs


def _headless_env() -> dict[str, str]:
    return {
        k: v
        for k, v in desktop_dialogs.os.environ.items()
        if k not in {"DISPLAY", "WAYLAND_DISPLAY"}
    }


class DesktopDialogsTest(unittest.TestCase):
    def test_pick_file_files_folder_and_save_zip_via_tk_subprocess(self) -> None:
        responses = [
            "\n  \n" + json.dumps({"path": "/music/song.mp3"}),
            json.dumps({"path": "/models/best.pt"}),
            json.dumps({"path": "/music/fallback.wav"}),
            json.dumps({"paths": ["/music/a.mp3", "", "/music/b.flac"]}),
            json.dumps({"paths": None}),
            json.dumps({"path": "/songs/MyPack"}),
            json.dumps({"path": "/tmp/chart.zip"}),
            json.dumps({"path": "/tmp/default.zip"}),
            json.dumps({"path": "/tmp/dotdot.zip"}),
            json.dumps({"path": "/tmp/dot.zip"}),
            json.dumps({"path": "/tmp/ctrl.zip"}),
            json.dumps({"path": "/tmp/drive.zip"}),
            json.dumps({"path": "/tmp/subdot.zip"}),
        ]
        captured_specs: list[dict[str, object]] = []

        def _fake_run(
            args: list[str], **kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            # Spec JSON must arrive via stdin, never as user-controlled argv.
            self.assertEqual(len(args), 3)
            captured_specs.append(json.loads(str(kwargs["input"])))
            return subprocess.CompletedProcess(
                args=[], returncode=0, stdout=responses.pop(0) + "\n", stderr=""
            )

        with (
            mock.patch.object(desktop_dialogs.sys, "platform", "linux"),
            mock.patch.dict(desktop_dialogs.os.environ, {"DISPLAY": ":0"}, clear=False),
            mock.patch.object(
                desktop_dialogs.wsl_gpu,
                "is_running_in_wsl",
                return_value=False,
                autospec=True,
            ),
            mock.patch.object(
                desktop_dialogs.shutil,
                "which",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                desktop_dialogs.subprocess_utils,
                "run_hidden",
                side_effect=_fake_run,
                autospec=True,
            ),
        ):
            self.assertEqual(desktop_dialogs.pick_file("audio"), "/music/song.mp3")
            self.assertEqual(
                desktop_dialogs.pick_file("model", title="Pick model"),
                "/models/best.pt",
            )
            self.assertEqual(
                desktop_dialogs.pick_file("unknown"), "/music/fallback.wav"
            )
            self.assertEqual(
                desktop_dialogs.pick_files("image"),
                ["/music/a.mp3", "/music/b.flac"],
            )
            self.assertEqual(desktop_dialogs.pick_files("unknown"), [])
            self.assertEqual(desktop_dialogs.pick_folder(), "/songs/MyPack")
            self.assertEqual(
                desktop_dialogs.save_zip(default_name="../evil/my.zip"),
                "/tmp/chart.zip",
            )
            self.assertEqual(
                desktop_dialogs.save_zip(default_name="///"),
                "/tmp/default.zip",
            )
            self.assertEqual(
                desktop_dialogs.save_zip(default_name="sub/.."),
                "/tmp/dotdot.zip",
            )
            self.assertEqual(
                desktop_dialogs.save_zip(default_name="."),
                "/tmp/dot.zip",
            )
            self.assertEqual(
                desktop_dialogs.save_zip(default_name="bad\r\nname.zip"),
                "/tmp/ctrl.zip",
            )
            self.assertEqual(
                desktop_dialogs.save_zip(default_name="C:evil.zip"),
                "/tmp/drive.zip",
            )
            self.assertEqual(
                desktop_dialogs.save_zip(default_name="sub/."),
                "/tmp/subdot.zip",
            )

        self.assertEqual(captured_specs[1]["title"], "Pick model")
        self.assertEqual(captured_specs[2]["title"], "Select audio file")
        self.assertEqual(captured_specs[6]["default_name"], "my.zip")
        self.assertEqual(captured_specs[7]["default_name"], "chart.zip")
        self.assertEqual(captured_specs[8]["default_name"], "chart.zip")
        self.assertEqual(captured_specs[9]["default_name"], "chart.zip")
        self.assertEqual(captured_specs[10]["default_name"], "badname.zip")
        self.assertEqual(captured_specs[11]["default_name"], "evil.zip")
        self.assertEqual(captured_specs[12]["default_name"], "chart.zip")

    def test_tk_subprocess_win32_wayland_and_error_paths(self) -> None:
        headless = _headless_env()

        with (
            mock.patch.object(desktop_dialogs.sys, "platform", "win32"),
            mock.patch.dict(desktop_dialogs.os.environ, headless, clear=True),
            mock.patch.object(
                desktop_dialogs.subprocess_utils,
                "run_hidden",
                return_value=subprocess.CompletedProcess(
                    args=[],
                    returncode=0,
                    stdout=json.dumps({"path": "C:\\music\\a.mp3"}) + "\n",
                    stderr="",
                ),
                autospec=True,
            ),
        ):
            self.assertEqual(desktop_dialogs.pick_file("audio"), "C:\\music\\a.mp3")

        wayland_env = {**headless, "WAYLAND_DISPLAY": "wayland-0"}
        with (
            mock.patch.object(desktop_dialogs.sys, "platform", "linux"),
            mock.patch.dict(desktop_dialogs.os.environ, wayland_env, clear=True),
            mock.patch.object(
                desktop_dialogs.wsl_gpu,
                "is_running_in_wsl",
                return_value=False,
                autospec=True,
            ),
            mock.patch.object(
                desktop_dialogs.shutil,
                "which",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                desktop_dialogs.subprocess_utils,
                "run_hidden",
                return_value=subprocess.CompletedProcess(
                    args=[],
                    returncode=0,
                    stdout=json.dumps({"path": "/wayland/song.ogg"}) + "\n",
                    stderr="",
                ),
                autospec=True,
            ),
        ):
            self.assertEqual(desktop_dialogs.pick_file(), "/wayland/song.ogg")

        failure_cases: list[object] = [
            OSError("tk launch failed"),
            subprocess.TimeoutExpired(cmd="python", timeout=1.0),
            subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="err"),
            subprocess.CompletedProcess(
                args=[], returncode=0, stdout="  \n", stderr=""
            ),
            subprocess.CompletedProcess(
                args=[], returncode=0, stdout="not-json\n", stderr=""
            ),
            subprocess.CompletedProcess(
                args=[],
                returncode=0,
                stdout=json.dumps(["not-a-dict"]) + "\n",
                stderr="",
            ),
        ]
        for outcome in failure_cases:
            with (
                mock.patch.object(desktop_dialogs.sys, "platform", "darwin"),
                mock.patch.dict(desktop_dialogs.os.environ, headless, clear=True),
                mock.patch.object(
                    desktop_dialogs.subprocess_utils,
                    "run_hidden",
                    side_effect=outcome if isinstance(outcome, BaseException) else None,
                    return_value=None
                    if isinstance(outcome, BaseException)
                    else outcome,
                    autospec=True,
                ),
                self.assertRaises(RuntimeError),
            ):
                desktop_dialogs.pick_file()

    def test_zenity_dialog_modes_cancel_and_fallbacks(self) -> None:
        zenity_cmds: list[list[str]] = []
        zenity_outcomes: list[subprocess.CompletedProcess[str] | BaseException] = [
            subprocess.CompletedProcess(
                args=[], returncode=0, stdout="/music/one.mp3\n", stderr=""
            ),
            subprocess.CompletedProcess(
                args=[],
                returncode=0,
                stdout="/music/a.mp3\n\n/music/b.flac\n",
                stderr="",
            ),
            subprocess.CompletedProcess(
                args=[], returncode=0, stdout="/songs/Pack\n", stderr=""
            ),
            subprocess.CompletedProcess(
                args=[], returncode=0, stdout="/out/chart.zip\n", stderr=""
            ),
            subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr=""),
            subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr=""),
            subprocess.CompletedProcess(args=[], returncode=2, stdout="", stderr="err"),
            OSError("zenity crashed"),
            subprocess.TimeoutExpired(cmd="zenity", timeout=1.0),
        ]

        def _fake_zenity(
            cmd: list[str], **_kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            zenity_cmds.append(list(cmd))
            nxt = zenity_outcomes.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            return nxt

        with (
            mock.patch.object(desktop_dialogs.sys, "platform", "linux"),
            mock.patch.dict(desktop_dialogs.os.environ, {"DISPLAY": ":0"}, clear=False),
            mock.patch.object(
                desktop_dialogs.wsl_gpu,
                "is_running_in_wsl",
                return_value=False,
                autospec=True,
            ),
            mock.patch.object(
                desktop_dialogs.shutil,
                "which",
                return_value="/usr/bin/zenity",
                autospec=True,
            ),
            mock.patch.object(
                desktop_dialogs.subprocess,
                "run",
                side_effect=_fake_zenity,
                autospec=True,
            ),
            mock.patch.object(
                desktop_dialogs.subprocess_utils,
                "run_hidden",
                return_value=subprocess.CompletedProcess(
                    args=[],
                    returncode=0,
                    stdout=json.dumps({"path": "/tk/fallback.mp3"}) + "\n",
                    stderr="",
                ),
                autospec=True,
            ),
        ):
            self.assertEqual(desktop_dialogs.pick_file("audio"), "/music/one.mp3")
            self.assertEqual(
                desktop_dialogs.pick_files("audio"),
                ["/music/a.mp3", "/music/b.flac"],
            )
            self.assertEqual(desktop_dialogs.pick_folder(title="Out"), "/songs/Pack")
            self.assertEqual(
                desktop_dialogs.save_zip(default_name="sub/export.zip"),
                "/out/chart.zip",
            )
            self.assertEqual(desktop_dialogs.pick_file("audio"), "")
            self.assertEqual(desktop_dialogs.pick_files("audio"), [])
            self.assertEqual(desktop_dialogs.pick_file("audio"), "/tk/fallback.mp3")
            self.assertEqual(desktop_dialogs.pick_file("audio"), "/tk/fallback.mp3")
            self.assertEqual(desktop_dialogs.pick_file("audio"), "/tk/fallback.mp3")

        self.assertIn("--multiple", zenity_cmds[1])
        self.assertIn("--directory", zenity_cmds[2])
        self.assertIn("--filename=export.zip", zenity_cmds[3])

        headless = _headless_env()
        with (
            mock.patch.object(desktop_dialogs.sys, "platform", "linux"),
            mock.patch.dict(desktop_dialogs.os.environ, headless, clear=True),
            mock.patch.object(
                desktop_dialogs.wsl_gpu,
                "is_running_in_wsl",
                return_value=False,
                autospec=True,
            ),
            mock.patch.object(
                desktop_dialogs.shutil,
                "which",
                return_value="/usr/bin/zenity",
                autospec=True,
            ),
            self.assertRaises(RuntimeError),
        ):
            desktop_dialogs.pick_file()

    def test_wsl_powershell_fallback_cancel_and_headless_errors(self) -> None:
        headless = _headless_env()
        with (
            mock.patch.object(desktop_dialogs.sys, "platform", "linux"),
            mock.patch.dict(desktop_dialogs.os.environ, headless, clear=True),
            mock.patch.object(
                desktop_dialogs.wsl_gpu,
                "is_running_in_wsl",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                desktop_dialogs.shutil,
                "which",
                return_value="/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe",
                autospec=True,
            ),
            mock.patch.object(
                desktop_dialogs.subprocess,
                "run",
                side_effect=[
                    subprocess.CompletedProcess(
                        args=[],
                        returncode=0,
                        stdout="D:\\StepMania\\Songs\r\n",
                        stderr="",
                    ),
                    subprocess.CompletedProcess(
                        args=[], returncode=0, stdout="  \r\n", stderr=""
                    ),
                    subprocess.CompletedProcess(
                        args=[], returncode=1, stdout="", stderr="err"
                    ),
                    OSError("ps failed"),
                    subprocess.TimeoutExpired(cmd="powershell.exe", timeout=1.0),
                ],
                autospec=True,
            ),
        ):
            self.assertEqual(desktop_dialogs.pick_folder(), "/mnt/d/StepMania/Songs")
            self.assertEqual(desktop_dialogs.pick_folder(), "")
            with self.assertRaises(RuntimeError):
                desktop_dialogs.pick_folder()
            with self.assertRaises(RuntimeError):
                desktop_dialogs.pick_folder()
            with self.assertRaises(RuntimeError):
                desktop_dialogs.pick_folder()
            with self.assertRaises(RuntimeError):
                desktop_dialogs.pick_file()

        with (
            mock.patch.object(desktop_dialogs.sys, "platform", "linux"),
            mock.patch.dict(desktop_dialogs.os.environ, headless, clear=True),
            mock.patch.object(
                desktop_dialogs.wsl_gpu,
                "is_running_in_wsl",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                desktop_dialogs.shutil,
                "which",
                return_value=None,
                autospec=True,
            ),
            self.assertRaises(RuntimeError),
        ):
            desktop_dialogs.pick_folder()

        with (
            mock.patch.object(desktop_dialogs.sys, "platform", "linux"),
            mock.patch.dict(desktop_dialogs.os.environ, headless, clear=True),
            mock.patch.object(
                desktop_dialogs.wsl_gpu,
                "is_running_in_wsl",
                return_value=False,
                autospec=True,
            ),
            self.assertRaises(RuntimeError),
        ):
            desktop_dialogs.pick_folder()

    def test_single_flight_dialog_lock_rejects_concurrent_dialog(self) -> None:
        entered = threading.Event()
        release = threading.Event()

        def _blocking_tk(
            args: list[str], **kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            del args, kwargs
            entered.set()
            release.wait(timeout=5.0)
            return subprocess.CompletedProcess(
                args=[],
                returncode=0,
                stdout=json.dumps({"path": "/songs/First"}) + "\n",
                stderr="",
            )

        first_result: list[str] = []
        with (
            mock.patch.object(desktop_dialogs.sys, "platform", "win32"),
            mock.patch.object(
                desktop_dialogs.subprocess_utils,
                "run_hidden",
                side_effect=_blocking_tk,
                autospec=True,
            ),
        ):
            worker = threading.Thread(
                target=lambda: first_result.append(desktop_dialogs.pick_folder()),
                daemon=True,
            )
            worker.start()
            self.assertTrue(entered.wait(timeout=5.0))
            try:
                with self.assertRaises(desktop_dialogs.DialogBusyError):
                    desktop_dialogs.pick_file()
            finally:
                release.set()
                worker.join(timeout=5.0)
        self.assertEqual(first_result, ["/songs/First"])


if __name__ == "__main__":
    unittest.main()
