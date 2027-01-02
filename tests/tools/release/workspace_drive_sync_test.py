from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import types
import unittest
from unittest import mock

from tools.release import workspace_drive_sync as sync_mod
from tools.release import workspace_drive_timer as timer_mod


def _find_real_rclone() -> str | None:
    found = shutil.which("rclone")
    if found:
        return found
    local = pathlib.Path.home() / ".local" / "bin" / "rclone"
    return str(local) if local.is_file() and os.access(local, os.X_OK) else None


def _make_stub_rclone(path: pathlib.Path, exit_code: int = 0) -> pathlib.Path:
    path.write_text(f"#!/bin/sh\nexit {exit_code}\n", encoding="utf-8")
    path.chmod(0o755)
    return path


class WorkspaceDriveSyncTest(unittest.TestCase):
    def test_facade_delegates_sync_lock_and_runs_monkeypatches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            root = base / "repo"
            state_dir = base / "state"
            root.mkdir()
            self.assertTrue(sync_mod._repo_root().is_dir())
            pairs = sync_mod.build_sync_pairs(root)
            self.assertEqual(len(pairs), 3)

            seen: list[list[str]] = []

            def _fake_run(
                cmd: list[str], **_kwargs: object
            ) -> subprocess.CompletedProcess[str]:
                seen.append(list(cmd))
                if cmd[1] == "lsf":
                    return subprocess.CompletedProcess(cmd, 0, "", "")
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with mock.patch.object(
                sync_mod.subprocess, "run", side_effect=_fake_run, autospec=True
            ):
                res = sync_mod.sync_pair(
                    pairs[0],
                    remote_base="gdrive:Test",
                    rclone_bin="/bin/rclone",
                    state_dir=state_dir,
                )
                self.assertEqual(res.returncode, 0)
                rc_all, results = sync_mod.sync_all_pairs(
                    repo_root=root,
                    rclone_bin="/bin/rclone",
                    state_dir=state_dir,
                )
                self.assertEqual(rc_all, 0)
                self.assertEqual(len(results), 3)

                run_dir = root / "experiments" / "colab" / "r1"
                run_dir.mkdir(parents=True)
                (run_dir / "w.pt").write_bytes(b"x")
                missing = sync_mod.list_missing_local_runs(
                    repo_root=root,
                    runs_remote="gdrive:Runs",
                    rclone_bin="/bin/rclone",
                )
                self.assertEqual([p.name for p in missing], ["r1"])
                self.assertEqual(
                    sync_mod.push_missing_local_runs(
                        repo_root=root,
                        runs_remote="gdrive:Runs",
                        rclone_bin="/bin/rclone",
                        state_dir=state_dir,
                    ),
                    0,
                )
            self.assertTrue(any(cmd[1] == "bisync" for cmd in seen))
            self.assertTrue(any(cmd[1] == "copy" for cmd in seen))

            fake_msvcrt = types.ModuleType("msvcrt")
            fake_msvcrt.LK_NBLCK = 2  # type: ignore[attr-defined]
            fake_msvcrt.LK_UNLCK = 0  # type: ignore[attr-defined]
            lock_calls: list[int] = []

            def _win_lock(_fd: int, mode: int, _nbytes: int) -> None:
                lock_calls.append(mode)

            fake_msvcrt.locking = _win_lock  # type: ignore[attr-defined]

            def _fake_import(name: str) -> object:
                if name == "fcntl":
                    raise ImportError("no fcntl")
                return fake_msvcrt

            with (
                mock.patch.object(
                    sync_mod.importlib,
                    "import_module",
                    side_effect=_fake_import,
                    autospec=True,
                ),
                mock.patch.object(
                    sync_mod.subprocess, "run", side_effect=_fake_run, autospec=True
                ),
            ):
                with sync_mod._try_file_lock(state_dir / "facade.lock") as acquired:
                    self.assertTrue(acquired)
                rc_win, _ = sync_mod.sync_all_pairs(
                    repo_root=root,
                    rclone_bin="/bin/rclone",
                    state_dir=state_dir,
                )
                self.assertEqual(rc_win, 0)
                self.assertEqual(
                    sync_mod.push_missing_local_runs(
                        repo_root=root,
                        runs_remote="gdrive:Runs",
                        rclone_bin="/bin/rclone",
                        state_dir=state_dir,
                    ),
                    0,
                )
            self.assertEqual(lock_calls, [2, 0, 2, 0, 2, 0])

            with contextlib.redirect_stdout(io.StringIO()) as out:
                sync_mod._print_sync_results(
                    [
                        sync_mod.PairSyncResult("ok_pair", 0, 0.25),
                        sync_mod.PairSyncResult("bad_pair", 4, 1.5, "meta boom"),
                    ]
                )
            rendered = out.getvalue()
            self.assertIn("[OK     ]", rendered)
            self.assertIn("ERR(4)", rendered)
            self.assertIn("-- meta boom", rendered)

    @unittest.skipIf(
        _find_real_rclone() is None, "rclone required for live bisync test"
    )
    def test_unmocked_rclone_bisync_filters_exclusions_and_resumable_push_runs(
        self,
    ) -> None:
        rclone_bin = _find_real_rclone()
        assert rclone_bin is not None
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            repo_a = base / "repo_a"
            repo_b = base / "repo_b"
            remote = base / "remote_workspace"
            runs_remote = base / "remote_runs"
            state_a = base / "state_a"
            state_b = base / "state_b"
            runs_remote.mkdir()

            (repo_a / ".agents/rules/evals").mkdir(parents=True)
            (repo_a / ".agents/rules/git-and-ci.md").write_text(
                "tracked\n", encoding="utf-8"
            )
            (repo_a / ".agents/rules/evals/git-and-ci.json").write_text(
                '{"v":1}\n', encoding="utf-8"
            )
            (repo_a / ".agents/rules/evals/scratch.tmp.json").write_text(
                '{"tmp":1}\n', encoding="utf-8"
            )
            (repo_a / ".agents/skills/demo/evals").mkdir(parents=True)
            (repo_a / ".agents/skills/demo/SKILL.md").write_text(
                "tracked skill\n", encoding="utf-8"
            )
            (repo_a / ".agents/skills/demo/evals/suite.json").write_text(
                '{"s":1}\n', encoding="utf-8"
            )
            (repo_a / "experiments/meta").mkdir(parents=True)
            (repo_a / "experiments/meta/stacker.pt").write_bytes(b"meta-v1")
            (repo_a / "experiments/meta/baseline.json").write_text(
                '{"b":1}\n', encoding="utf-8"
            )
            (repo_a / "experiments/meta/temp.tmp").write_bytes(b"ignore")
            (repo_a / "experiments/meta/part.partial").write_bytes(b"ignore")
            (repo_a / "logs/agent_evals").mkdir(parents=True)
            (repo_a / "logs/agent_evals/run1.json").write_text(
                '{"ok":true}\n', encoding="utf-8"
            )
            (repo_a / "output/pack").mkdir(parents=True)
            (repo_a / "output/pack/chart.sm").write_text(
                "#TITLE:SkipMe;\n", encoding="utf-8"
            )

            rc_a, res_a = sync_mod.sync_all_pairs(
                repo_root=repo_a,
                remote_base=str(remote),
                rclone_bin=rclone_bin,
                state_dir=state_a,
                resync=True,
                resync_mode="newer",
            )
            self.assertEqual(rc_a, 0, res_a)
            self.assertTrue(
                (remote / "agents_evals/rules/evals/git-and-ci.json").is_file()
            )
            self.assertTrue(
                (remote / "agents_evals/skills/demo/evals/suite.json").is_file()
            )
            self.assertFalse(
                (remote / "agents_evals/rules/evals/scratch.tmp.json").exists()
            )
            self.assertFalse((remote / "agents_evals/rules/git-and-ci.md").exists())
            self.assertFalse((remote / "agents_evals/skills/demo/SKILL.md").exists())
            self.assertFalse((remote / "experiments_meta/temp.tmp").exists())
            self.assertFalse((remote / "experiments_meta/part.partial").exists())
            self.assertFalse((remote / "output").exists())

            repo_b.mkdir()
            rc_b, res_b = sync_mod.sync_all_pairs(
                repo_root=repo_b,
                remote_base=str(remote),
                rclone_bin=rclone_bin,
                state_dir=state_b,
                resync=True,
                resync_mode="newer",
            )
            self.assertEqual(rc_b, 0, res_b)
            self.assertEqual(
                (repo_b / ".agents/rules/evals/git-and-ci.json").read_text(
                    encoding="utf-8"
                ),
                '{"v":1}\n',
            )
            self.assertEqual(
                (repo_b / "experiments/meta/stacker.pt").read_bytes(), b"meta-v1"
            )
            self.assertEqual(
                (repo_b / "logs/agent_evals/run1.json").read_text(encoding="utf-8"),
                '{"ok":true}\n',
            )
            self.assertFalse((repo_b / "output").exists())

            (repo_b / ".agents/rules/evals/git-and-ci.json").write_text(
                '{"v":2}\n', encoding="utf-8"
            )
            (repo_b / "experiments/meta/stacker.pt").write_bytes(b"meta-v2")
            rc_b2, res_b2 = sync_mod.sync_all_pairs(
                repo_root=repo_b,
                remote_base=str(remote),
                rclone_bin=rclone_bin,
                state_dir=state_b,
            )
            self.assertEqual(rc_b2, 0, res_b2)
            rc_a2, res_a2 = sync_mod.sync_all_pairs(
                repo_root=repo_a,
                remote_base=str(remote),
                rclone_bin=rclone_bin,
                state_dir=state_a,
            )
            self.assertEqual(rc_a2, 0, res_a2)
            self.assertEqual(
                (repo_a / ".agents/rules/evals/git-and-ci.json").read_text(
                    encoding="utf-8"
                ),
                '{"v":2}\n',
            )
            self.assertEqual(
                (repo_a / "experiments/meta/stacker.pt").read_bytes(), b"meta-v2"
            )

            colab = repo_a / "experiments/colab"
            (colab / "existing_run").mkdir(parents=True)
            (colab / "existing_run/a.pt").write_bytes(b"local")
            (runs_remote / "existing_run").mkdir()
            (runs_remote / "existing_run/a.pt").write_bytes(b"remote-keep")
            (colab / "empty_nested/sub/leaf").mkdir(parents=True)
            (colab / "symlink_escape").symlink_to(repo_a / "output")
            (colab / "fresh_run").mkdir()
            (colab / "fresh_run/best.pt").write_bytes(b"fresh")
            (colab / "fresh_run/ignored.tmp").write_bytes(b"junk")
            (colab / "partial_run").mkdir()
            (colab / "partial_run/part1.pt").write_bytes(b"p1")
            (colab / "partial_run/part2.pt").write_bytes(b"p2")
            (runs_remote / "partial_run").mkdir()
            (runs_remote / "partial_run/part1.pt").write_bytes(b"p1")
            (colab / "readme.txt").write_text("x", encoding="utf-8")

            push_state = base / "push_state"
            timer_mod.atomic_write_text(
                push_state / "push_runs_in_progress.json",
                json.dumps(["partial_run", "deleted_stale_run"]),
            )
            rc_push = sync_mod.push_missing_local_runs(
                repo_root=repo_a,
                runs_remote=str(runs_remote),
                rclone_bin=rclone_bin,
                state_dir=push_state,
            )
            self.assertEqual(rc_push, 0)
            self.assertEqual((runs_remote / "fresh_run/best.pt").read_bytes(), b"fresh")
            self.assertFalse((runs_remote / "fresh_run/ignored.tmp").exists())
            self.assertEqual((runs_remote / "partial_run/part2.pt").read_bytes(), b"p2")
            self.assertEqual(
                (runs_remote / "existing_run/a.pt").read_bytes(), b"remote-keep"
            )
            self.assertFalse((runs_remote / "empty_nested").exists())
            self.assertFalse((runs_remote / "symlink_escape").exists())
            self.assertEqual(
                sync_mod.push_missing_local_runs(
                    repo_root=repo_a,
                    runs_remote=str(runs_remote),
                    rclone_bin=rclone_bin,
                    state_dir=push_state,
                ),
                0,
            )
            self.assertEqual(
                sync_mod._load_in_progress_runs(
                    push_state / "push_runs_in_progress.json"
                ),
                set(),
            )

    def test_main_cli_real_git_and_stub_rclone_without_internal_mocks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            home = base / "home"
            root = base / "repo"
            home.mkdir()
            root.mkdir()
            rclone_ok = _make_stub_rclone(base / "rclone_ok", exit_code=0)
            rclone_fail = _make_stub_rclone(base / "rclone_fail", exit_code=9)

            subprocess.run(
                ["git", "init", "-b", "master", str(root)],
                check=True,
                capture_output=True,
            )

            with mock.patch.dict(os.environ, {"HOME": str(home)}, clear=False):
                with mock.patch.object(
                    timer_mod.shutil, "which", return_value=None, autospec=True
                ):
                    self.assertEqual(
                        sync_mod.main(["--status", "--repo-root", str(root)]), 0
                    )
                    self.assertEqual(
                        sync_mod.main(["--install-timer", "--repo-root", str(root)]), 1
                    )
                    self.assertEqual(sync_mod.main(["--uninstall-timer"]), 0)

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
                        return_value=subprocess.CompletedProcess([], 0, "", ""),
                        autospec=True,
                    ),
                ):
                    self.assertEqual(
                        sync_mod.main(
                            [
                                "--install-timer",
                                "--repo-root",
                                str(root),
                                "--rclone-bin",
                                str(rclone_ok),
                            ]
                        ),
                        0,
                    )

                self.assertEqual(
                    sync_mod.main(
                        [
                            "--push-local-runs",
                            "--repo-root",
                            str(root),
                            "--rclone-bin",
                            str(rclone_ok),
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    sync_mod.main(
                        [
                            "--repo-root",
                            str(root),
                            "--rclone-bin",
                            str(rclone_ok),
                        ]
                    ),
                    0,
                )

                self.assertEqual(
                    sync_mod.main(
                        [
                            "--init",
                            "--repo-root",
                            str(root),
                            "--rclone-bin",
                            str(rclone_ok),
                        ]
                    ),
                    1,
                )

                fresh_home = base / "dry_home"
                fresh_home.mkdir()
                with mock.patch.dict(
                    os.environ, {"HOME": str(fresh_home)}, clear=False
                ):
                    self.assertEqual(
                        sync_mod.main(
                            [
                                "--init",
                                "--dry-run",
                                "--skip-models",
                                "--repo-root",
                                str(root),
                                "--rclone-bin",
                                str(rclone_ok),
                            ]
                        ),
                        0,
                    )
                self.assertFalse((fresh_home / ".cache").exists())
                cfg_check = subprocess.run(
                    [
                        "git",
                        "-C",
                        str(root),
                        "config",
                        "--local",
                        "--get",
                        "stepcovnet.driveSync",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(cfg_check.returncode, 0)

                hook = root / "scripts" / "git_hooks" / "pre-push"
                hook.parent.mkdir(parents=True)
                hook.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

                self.assertEqual(
                    sync_mod.main(
                        [
                            "--init",
                            "--repo-root",
                            str(root),
                            "--rclone-bin",
                            str(rclone_fail),
                        ]
                    ),
                    1,
                )
                for key in ("stepcovnet.driveSync", "core.hooksPath"):
                    cfg = subprocess.run(
                        ["git", "-C", str(root), "config", "--local", "--get", key],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertNotEqual(cfg.returncode, 0)

                self.assertEqual(
                    sync_mod.main(
                        [
                            "--init",
                            "--skip-timer",
                            "--repo-root",
                            str(root),
                            "--rclone-bin",
                            str(rclone_ok),
                        ]
                    ),
                    1,
                )

                non_git = base / "not_a_git_repo"
                (non_git / "scripts" / "git_hooks").mkdir(parents=True)
                (non_git / "scripts" / "git_hooks" / "pre-push").write_text(
                    "#!/bin/sh\nexit 0\n", encoding="utf-8"
                )
                self.assertEqual(
                    sync_mod.main(
                        [
                            "--init",
                            "--skip-models",
                            "--skip-timer",
                            "--repo-root",
                            str(non_git),
                            "--rclone-bin",
                            str(rclone_ok),
                        ]
                    ),
                    1,
                )

                with mock.patch.object(
                    timer_mod.subprocess,
                    "run",
                    side_effect=lambda cmd, **_kw: subprocess.CompletedProcess(
                        cmd,
                        1 if "stepcovnet.driveSync" in [str(a) for a in cmd] else 0,
                        "",
                        "locked",
                    ),
                    autospec=True,
                ):
                    self.assertEqual(
                        sync_mod.main(
                            [
                                "--init",
                                "--skip-models",
                                "--skip-timer",
                                "--repo-root",
                                str(root),
                                "--rclone-bin",
                                str(rclone_ok),
                            ]
                        ),
                        1,
                    )

                model_script = root / "scripts" / "sync_generation_models.py"
                model_script.write_text("import sys; sys.exit(2)\n", encoding="utf-8")
                self.assertEqual(
                    sync_mod.main(
                        [
                            "--init",
                            "--dry-run",
                            "--repo-root",
                            str(root),
                            "--rclone-bin",
                            str(rclone_ok),
                        ]
                    ),
                    2,
                )

                model_script.write_text("import sys; sys.exit(0)\n", encoding="utf-8")
                with mock.patch.object(
                    timer_mod.shutil, "which", return_value=None, autospec=True
                ):
                    self.assertEqual(
                        sync_mod.main(
                            [
                                "--init",
                                "--repo-root",
                                str(root),
                                "--rclone-bin",
                                str(rclone_ok),
                            ]
                        ),
                        1,
                    )

                path_bin_dir = base / "bin_on_path"
                path_bin_dir.mkdir()
                _make_stub_rclone(path_bin_dir / "rclone", exit_code=0)
                with mock.patch.dict(
                    os.environ,
                    {"PATH": f"{path_bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"},
                    clear=False,
                ):
                    self.assertEqual(
                        sync_mod.main(
                            [
                                "--init",
                                "--skip-timer",
                                "--repo-root",
                                str(root),
                            ]
                        ),
                        0,
                    )
                self.assertEqual(
                    subprocess.check_output(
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
                    ).strip(),
                    "true",
                )
                self.assertEqual(
                    subprocess.check_output(
                        ["git", "-C", str(root), "config", "--get", "core.hooksPath"],
                        text=True,
                    ).strip(),
                    "scripts/git_hooks",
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
                        return_value=subprocess.CompletedProcess([], 0, "", ""),
                        autospec=True,
                    ),
                ):
                    self.assertEqual(
                        sync_mod.main(
                            [
                                "--init",
                                "--skip-models",
                                "--repo-root",
                                str(root),
                                "--rclone-bin",
                                str(rclone_ok),
                            ]
                        ),
                        0,
                    )
                svc_text = (
                    home / ".config/systemd/user/stepcovnet-drive-sync.service"
                ).read_text(encoding="utf-8")
                self.assertIn(f'--rclone-bin "{rclone_ok}"', svc_text)


if __name__ == "__main__":
    unittest.main()
