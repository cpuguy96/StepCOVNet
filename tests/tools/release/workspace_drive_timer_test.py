from __future__ import annotations

import contextlib
import io
import json
import pathlib
import subprocess
import tempfile
import unittest
from unittest import mock

from tools.release import workspace_drive_timer as timer_mod


class WorkspaceDriveTimerTest(unittest.TestCase):
    def test_validation_rejects_injection_empty_and_invalid_intervals(self) -> None:
        self.assertEqual(
            timer_mod.validate_remote_path("  gdrive:StepCOVNet/ws  "),
            "gdrive:StepCOVNet/ws",
        )
        self.assertEqual(
            timer_mod.validate_remote_path("/tmp/local_drive_mirror"),
            "/tmp/local_drive_mirror",
        )
        for bad_remote in (
            "",
            "   ",
            "/",
            "///",
            "C:",
            "C:/",
            "gdrive:",
            "gdrive:/",
            "gdrive:../other",
            "gdrive:..\\other",
            "gdrive:StepCOVNet/../other",
            "gdrive:foo:../other",
            ":local:../other",
            "/tmp/../etc:foo",
            "../a:b",
            "C:../Windows",
            "-flag",
            "--config=/etc/x",
            "gdrive:a\nb",
            "gdrive:a\u2028b",
        ):
            with self.assertRaises(ValueError):
                timer_mod.validate_remote_path(bad_remote)

        self.assertEqual(timer_mod.validate_timer_interval(" 10min "), "10min")
        for bad_interval in ("", "0min", "10min\nExecStart=/bin/sh", "every 5 min"):
            with self.assertRaises(ValueError):
                timer_mod.validate_timer_interval(bad_interval)

        with self.assertRaises(ValueError):
            timer_mod.validate_no_control_chars("ok\x00bad", field_name="x")

    def test_state_dir_scoping_and_executable_rclone_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            repo_a = base / "repo_a"
            repo_b = base / "repo_b"
            repo_a.mkdir()
            repo_b.mkdir()

            self.assertEqual(
                timer_mod.default_state_dir(home_dir=base),
                base / ".cache" / "stepcovnet" / "drive_sync",
            )
            self.assertEqual(
                timer_mod.default_state_dir(),
                pathlib.Path.home() / ".cache" / "stepcovnet" / "drive_sync",
            )
            dir_a = timer_mod.default_state_dir(
                repo_root=repo_a, remote_base="gdrive:A", home_dir=base
            )
            dir_b = timer_mod.default_state_dir(
                repo_root=repo_b, remote_base="gdrive:A", home_dir=base
            )
            dir_a2 = timer_mod.default_state_dir(
                repo_root=repo_a, remote_base="gdrive:B", home_dir=base
            )
            self.assertNotEqual(dir_a, dir_b)
            self.assertNotEqual(dir_a, dir_a2)
            self.assertEqual(
                timer_mod.default_state_dir(
                    repo_root=repo_a, remote_base="gdrive:A/", home_dir=base
                ),
                dir_a,
            )

            # Non-executable file must be rejected; executable file accepted.
            non_exec = base / "not_exec_rclone"
            non_exec.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            non_exec.chmod(0o644)
            exec_bin = base / "exec_rclone"
            exec_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            exec_bin.chmod(0o755)

            with mock.patch.object(
                timer_mod.shutil, "which", return_value=str(exec_bin), autospec=True
            ):
                self.assertEqual(
                    timer_mod.resolve_rclone_binary("rclone"), str(exec_bin)
                )
                self.assertEqual(timer_mod.resolve_rclone_binary(), str(exec_bin))

            with mock.patch.object(
                timer_mod.shutil, "which", return_value=None, autospec=True
            ):
                with self.assertRaises(ValueError):
                    timer_mod.resolve_rclone_binary("-flag")
                with self.assertRaises(FileNotFoundError):
                    timer_mod.resolve_rclone_binary(str(non_exec))
                self.assertEqual(
                    timer_mod.resolve_rclone_binary(str(exec_bin)), str(exec_bin)
                )
                with self.assertRaises(FileNotFoundError):
                    timer_mod.resolve_rclone_binary(home_dir=base)
                local_bin = base / ".local" / "bin" / "rclone"
                local_bin.parent.mkdir(parents=True)
                local_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                local_bin.chmod(0o644)
                with self.assertRaises(FileNotFoundError):
                    timer_mod.resolve_rclone_binary(home_dir=base)
                local_bin.chmod(0o755)
                self.assertEqual(
                    timer_mod.resolve_rclone_binary(home_dir=base), str(local_bin)
                )

    def test_systemd_escaping_install_and_uninstall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            home = base / "home"
            home.mkdir()
            tricky_repo = base / 'my "repo" %u $HOME \\dir'
            tricky_repo.mkdir()

            svc, tmr = timer_mod.render_systemd_units(
                repo_root=tricky_repo,
                python_bin="/usr/bin/python3",
                remote_base="gdrive:StepCOVNet/ws$1%2",
                interval="5min",
                rclone_bin="/opt/bin/rclone",
            )
            self.assertIn("%%u", svc)
            self.assertIn("$$HOME", svc)
            self.assertIn('\\"repo\\"', svc)
            self.assertIn("\\\\dir", svc)
            self.assertIn("gdrive:StepCOVNet/ws$$1%%2", svc)
            self.assertIn('--rclone-bin "/opt/bin/rclone"', svc)
            self.assertNotIn("Persistent=true", tmr)
            self.assertNotIn("After=network-online.target", svc)
            self.assertIn("OnUnitActiveSec=5min", tmr)

            with self.assertRaises(ValueError):
                timer_mod.render_systemd_units(
                    repo_root=tricky_repo,
                    python_bin="/usr/bin/python3\nExecStartPre=/bin/evil",
                )
            with self.assertRaises(ValueError):
                timer_mod.render_systemd_units(
                    repo_root=tricky_repo,
                    python_bin="/usr/bin/python3",
                    rclone_bin="--evil",
                )
            with self.assertRaises(ValueError):
                timer_mod._escape_systemd_path_value(
                    "/tmp/trailing\\", field_name="repo_root"
                )

            # Atomic write failure cleans up temp file cleanly.
            target_file = base / "atomic.txt"
            with (
                mock.patch.object(
                    timer_mod.tempfile,
                    "NamedTemporaryFile",
                    side_effect=OSError("disk full"),
                    autospec=True,
                ),
                self.assertRaises(OSError),
            ):
                timer_mod.atomic_write_text(target_file, "x")
            with (
                mock.patch.object(
                    pathlib.Path,
                    "replace",
                    side_effect=OSError("replace fail"),
                    autospec=True,
                ),
                self.assertRaises(OSError),
            ):
                timer_mod.atomic_write_text(target_file, "x")
            self.assertFalse(target_file.exists())

            # No systemctl -> writes units and returns False; uninstall cleans up.
            clean_repo = base / "repo"
            clean_repo.mkdir()
            with mock.patch.object(
                timer_mod.shutil, "which", return_value=None, autospec=True
            ):
                self.assertFalse(
                    timer_mod.install_systemd_timer(repo_root=clean_repo, home_dir=home)
                )
                self.assertTrue(
                    (
                        home / ".config/systemd/user/stepcovnet-drive-sync.timer"
                    ).is_file()
                )
                self.assertEqual(timer_mod.uninstall_systemd_timer(home_dir=home), 0)
                self.assertFalse(
                    (home / ".config/systemd/user/stepcovnet-drive-sync.timer").exists()
                )

            # systemctl install error branch.
            with (
                mock.patch.object(
                    timer_mod.shutil,
                    "which",
                    return_value="/usr/bin/systemctl",
                    autospec=True,
                ),
                mock.patch.object(
                    timer_mod.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess([], 1, "", "dbus err"),
                    autospec=True,
                ),
            ):
                self.assertFalse(
                    timer_mod.install_systemd_timer(repo_root=clean_repo, home_dir=home)
                )

            # systemctl install success, uninstall reload failure, and uninstall success.
            seen_cmds: list[list[str]] = []

            def _ok_sys(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                seen_cmds.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with (
                mock.patch.object(
                    timer_mod.shutil,
                    "which",
                    return_value="/usr/bin/systemctl",
                    autospec=True,
                ),
                mock.patch.object(
                    timer_mod.subprocess, "run", side_effect=_ok_sys, autospec=True
                ),
            ):
                self.assertTrue(
                    timer_mod.install_systemd_timer(repo_root=clean_repo, home_dir=home)
                )
                self.assertEqual(
                    seen_cmds,
                    [
                        ["systemctl", "--user", "daemon-reload"],
                        [
                            "systemctl",
                            "--user",
                            "enable",
                            "--now",
                            "stepcovnet-drive-sync.timer",
                        ],
                    ],
                )
                self.assertEqual(timer_mod.uninstall_systemd_timer(home_dir=home), 0)

            with (
                mock.patch.object(
                    timer_mod.shutil,
                    "which",
                    return_value="/usr/bin/systemctl",
                    autospec=True,
                ),
                mock.patch.object(
                    timer_mod.subprocess,
                    "run",
                    side_effect=[
                        subprocess.CompletedProcess([], 0, "", ""),
                        subprocess.CompletedProcess([], 4, "", "reload failed"),
                    ],
                    autospec=True,
                ),
            ):
                self.assertEqual(timer_mod.uninstall_systemd_timer(home_dir=home), 4)

    def test_git_config_local_toggle_and_status_resilience(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "repo"
            home = pathlib.Path(tmp) / "home"
            root.mkdir()
            home.mkdir()
            subprocess.run(
                ["git", "init", "-b", "master", str(root)],
                check=True,
                capture_output=True,
            )
            self.assertTrue(timer_mod.set_git_drive_sync_enabled(root, enabled=True))
            val = subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(root),
                    "config",
                    "--local",
                    "--get",
                    "stepcovnet.driveSync",
                ],
                text=True,
            ).strip()
            self.assertEqual(val, "true")
            self.assertTrue(timer_mod.set_git_drive_sync_enabled(root, enabled=False))
            val_off = subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(root),
                    "config",
                    "--local",
                    "--get",
                    "stepcovnet.driveSync",
                ],
                text=True,
            ).strip()
            self.assertEqual(val_off, "false")

            # Never run + unavailable systemctl.
            with (
                mock.patch.object(
                    timer_mod.shutil, "which", return_value=None, autospec=True
                ),
                contextlib.redirect_stdout(io.StringIO()) as out1,
            ):
                self.assertEqual(
                    timer_mod.print_status(repo_root=root, home_dir=home), 0
                )
            self.assertIn("last run: never", out1.getvalue())
            self.assertIn("unavailable", out1.getvalue())

            st_dir = timer_mod.default_state_dir(repo_root=root, home_dir=home)
            st_dir.mkdir(parents=True)

            # Corrupt JSON handled gracefully without raising.
            (st_dir / "status.json").write_text("{corrupt", encoding="utf-8")
            with (
                mock.patch.object(
                    timer_mod.shutil, "which", return_value=None, autospec=True
                ),
                contextlib.redirect_stdout(io.StringIO()) as out_corrupt,
            ):
                self.assertEqual(
                    timer_mod.print_status(repo_root=root, state_dir=st_dir), 0
                )
            self.assertIn("unreadable status", out_corrupt.getvalue())

            # Non-dict JSON handled gracefully.
            (st_dir / "status.json").write_text("[]", encoding="utf-8")
            with (
                mock.patch.object(
                    timer_mod.shutil, "which", return_value=None, autospec=True
                ),
                contextlib.redirect_stdout(io.StringIO()) as out_list,
            ):
                self.assertEqual(
                    timer_mod.print_status(repo_root=root, state_dir=st_dir), 0
                )
            self.assertIn("malformed status payload", out_list.getvalue())

            # Valid status payload with non-dict pair entry skipped + active timer.
            (st_dir / "status.json").write_text(
                json.dumps(
                    {
                        "timestamp_utc": "2026-12-27T00:00:00Z",
                        "mode": "sync",
                        "ok": False,
                        "duration_sec": 1.2,
                        "pairs": [
                            "ignore-non-dict",
                            {
                                "name": "agents_evals",
                                "returncode": 0,
                                "elapsed_sec": 0.4,
                            },
                            {
                                "name": "experiments_meta",
                                "returncode": 2,
                                "elapsed_sec": 0.8,
                                "stderr_tail": "timeout",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with (
                mock.patch.object(
                    timer_mod.shutil,
                    "which",
                    return_value="/usr/bin/systemctl",
                    autospec=True,
                ),
                mock.patch.object(
                    timer_mod.subprocess,
                    "run",
                    side_effect=[
                        subprocess.CompletedProcess([], 0, "true\n", ""),
                        subprocess.CompletedProcess([], 0, "active\n", ""),
                    ],
                    autospec=True,
                ),
                contextlib.redirect_stdout(io.StringIO()) as out2,
            ):
                self.assertEqual(
                    timer_mod.print_status(repo_root=root, state_dir=st_dir), 0
                )
            txt = out2.getvalue()
            self.assertIn("active", txt)
            self.assertIn("ERR(2)", txt)
            self.assertIn("-- timeout", txt)

            with (
                mock.patch.object(
                    timer_mod.shutil,
                    "which",
                    return_value="/usr/bin/systemctl",
                    autospec=True,
                ),
                mock.patch.object(
                    timer_mod.subprocess,
                    "run",
                    side_effect=[
                        subprocess.CompletedProcess([], 1, "", ""),
                        subprocess.CompletedProcess([], 3, "", ""),
                    ],
                    autospec=True,
                ),
                contextlib.redirect_stdout(io.StringIO()) as out3,
            ):
                self.assertEqual(
                    timer_mod.print_status(repo_root=root, state_dir=st_dir), 0
                )
            self.assertIn("unset", out3.getvalue())
            self.assertIn("rc=3", out3.getvalue())


if __name__ == "__main__":
    unittest.main()
