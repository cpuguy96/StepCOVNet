from __future__ import annotations

import json
import pathlib
import subprocess
import tempfile
import types
import unittest
from unittest import mock

from tools.release import workspace_drive_runs as runs_mod
from tools.release import workspace_drive_timer as timer_mod


class WorkspaceDriveRunsTest(unittest.TestCase):
    def test_assert_safe_local_root_guards_symlinks_and_forbidden_targets(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            root = base / "repo"
            outside = base / "outside"
            root.mkdir()
            outside.mkdir()

            (root / "output").mkdir()
            bad_out = root / "bad_out"
            bad_out.symlink_to(root / "output")
            with self.assertRaises(ValueError):
                runs_mod.assert_safe_local_root(bad_out, repo_root=root)

            bad_ext = root / "bad_ext"
            bad_ext.symlink_to(outside)
            with self.assertRaises(ValueError):
                runs_mod.assert_safe_local_root(bad_ext, repo_root=root)
            with self.assertRaises(ValueError):
                runs_mod.assert_safe_local_root(bad_ext, repo_root=None)

            (root / "real_dir").mkdir()
            (root / "sym_parent").symlink_to(root / "real_dir")
            with self.assertRaises(ValueError):
                runs_mod.assert_safe_local_root(
                    root / "sym_parent" / "meta", repo_root=root
                )

            sibling_colab = base / "win_mirror" / "colab"
            sibling_colab.mkdir(parents=True)
            (root / "experiments").mkdir()
            (root / "experiments" / "colab").symlink_to(sibling_colab)
            runs_mod.assert_safe_local_root(
                root / "experiments" / "colab",
                repo_root=root,
                allow_external_colab_symlink=True,
            )
            (root / "experiments" / "colab").unlink()
            (root / "experiments" / "colab").symlink_to(outside)
            with self.assertRaises(ValueError):
                runs_mod.assert_safe_local_root(
                    root / "experiments" / "colab",
                    repo_root=root,
                    allow_external_colab_symlink=True,
                )

    def test_try_file_lock_posix_and_windows_msvcrt_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = pathlib.Path(tmp) / "state" / "sync.lock"

            with runs_mod.try_file_lock(lock_path) as first:
                self.assertTrue(first)
                with runs_mod.try_file_lock(lock_path) as second:
                    self.assertFalse(second)

            fake_msvcrt = types.ModuleType("msvcrt")
            fake_msvcrt.LK_NBLCK = 2  # type: ignore[attr-defined]
            fake_msvcrt.LK_UNLCK = 0  # type: ignore[attr-defined]
            lock_calls: list[int] = []

            def _win_lock(_fd: int, mode: int, _nbytes: int) -> None:
                lock_calls.append(mode)
                if mode == 2 and len(lock_calls) > 1:
                    raise OSError("locked")

            fake_msvcrt.locking = _win_lock  # type: ignore[attr-defined]

            def _fake_import(name: str) -> object:
                if name == "fcntl":
                    raise ImportError("no fcntl on Windows")
                return fake_msvcrt

            with mock.patch.object(
                runs_mod.importlib,
                "import_module",
                side_effect=_fake_import,
                autospec=True,
            ) as m_imp:
                with runs_mod.try_file_lock(lock_path) as acquired:
                    self.assertTrue(acquired)
                with runs_mod.try_file_lock(lock_path) as contended:
                    self.assertFalse(contended)
            self.assertEqual(m_imp.call_count, 4)
            self.assertEqual(lock_calls, [2, 0, 2])

    def test_push_runs_errors_lock_resume_and_default_delegation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            root = base / "repo"
            state_dir = base / "state"
            root.mkdir()

            prog = state_dir / "push_runs_in_progress.json"
            self.assertEqual(runs_mod.load_in_progress_runs(prog), set())
            timer_mod.atomic_write_text(prog, "{bad")
            self.assertEqual(runs_mod.load_in_progress_runs(prog), set())
            timer_mod.atomic_write_text(prog, json.dumps({"not": "a list"}))
            self.assertEqual(runs_mod.load_in_progress_runs(prog), set())

            self.assertEqual(
                runs_mod.list_missing_local_runs(
                    repo_root=root,
                    runs_remote="gdrive:Runs",
                    rclone_bin="/bin/rclone",
                ),
                [],
            )
            run_dir = root / "experiments" / "colab" / "r1"
            run_dir.mkdir(parents=True)
            (run_dir / "w.pt").write_bytes(b"x")

            with (
                mock.patch.object(
                    runs_mod.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess([], 1, "", "lsf err"),
                    autospec=True,
                ) as m_lsf,
                self.assertRaises(RuntimeError),
            ):
                runs_mod.list_missing_local_runs(
                    repo_root=root,
                    runs_remote="gdrive:Runs",
                    rclone_bin="/bin/rclone",
                )
            m_lsf.assert_called_once()

            with runs_mod.try_file_lock(state_dir / "push_runs.lock"):
                self.assertEqual(
                    runs_mod.push_missing_local_runs(
                        repo_root=root,
                        runs_remote="gdrive:Runs",
                        rclone_bin="/bin/rclone",
                        state_dir=state_dir,
                    ),
                    0,
                )

            seen: list[list[str]] = []

            def _dry_and_fail(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                seen.append(list(cmd))
                if cmd[1] == "lsf":
                    return subprocess.CompletedProcess(cmd, 0, "", "")
                return subprocess.CompletedProcess(cmd, 0 if "--dry-run" in cmd else 6)

            with mock.patch.object(
                runs_mod.subprocess,
                "run",
                side_effect=_dry_and_fail,
                autospec=True,
            ):
                self.assertEqual(
                    runs_mod.push_missing_local_runs(
                        repo_root=root,
                        runs_remote="gdrive:Runs",
                        rclone_bin="/bin/rclone",
                        home_dir=base,
                        dry_run=True,
                    ),
                    0,
                )
                self.assertEqual(
                    runs_mod.push_missing_local_runs(
                        repo_root=root,
                        runs_remote="gdrive:Runs",
                        rclone_bin="/bin/rclone",
                        state_dir=state_dir,
                    ),
                    6,
                )
            self.assertIn("--dry-run", seen[1])
            self.assertIn("--skip-links", seen[1])
            self.assertIn("--ignore-existing", seen[1])
            self.assertEqual(runs_mod.load_in_progress_runs(prog), {"r1"})

            colab_root = root / "experiments" / "colab"
            (colab_root / "note.txt").write_text("ignore", encoding="utf-8")
            (colab_root / "r_empty").mkdir()
            r_done = colab_root / "r_done"
            r_done.mkdir()
            (r_done / "done.pt").write_bytes(b"d")
            outside = base / "outside_run"
            outside.mkdir()
            (outside / "x.pt").write_bytes(b"o")
            (colab_root / "r_sym").symlink_to(outside)

            def _lsf_and_ok(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                if cmd[1] == "lsf":
                    return subprocess.CompletedProcess(cmd, 0, "r1/\nr_done/\n", "")
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with mock.patch.object(
                runs_mod.subprocess,
                "run",
                side_effect=_lsf_and_ok,
                autospec=True,
            ):
                missing = runs_mod.list_missing_local_runs(
                    repo_root=root,
                    runs_remote="gdrive:Runs",
                    rclone_bin="/bin/rclone",
                    in_progress={"r1"},
                )
                self.assertEqual([p.name for p in missing], ["r1"])
                self.assertEqual(
                    runs_mod.push_missing_local_runs(
                        repo_root=root,
                        runs_remote="gdrive:Runs",
                        rclone_bin="/bin/rclone",
                        state_dir=state_dir,
                    ),
                    0,
                )
                self.assertEqual(runs_mod.load_in_progress_runs(prog), set())

            timer_mod.atomic_write_text(prog, json.dumps(["r_empty"]))
            with mock.patch.object(
                runs_mod.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0, "r1/\nr_done/\n", ""),
                autospec=True,
            ) as mock_noop_run:
                self.assertEqual(
                    runs_mod.push_missing_local_runs(
                        repo_root=root,
                        runs_remote="gdrive:Runs",
                        rclone_bin="/bin/rclone",
                        state_dir=state_dir,
                    ),
                    0,
                )
                self.assertEqual(mock_noop_run.call_count, 1)
            self.assertEqual(runs_mod.load_in_progress_runs(prog), set())


if __name__ == "__main__":
    unittest.main()
