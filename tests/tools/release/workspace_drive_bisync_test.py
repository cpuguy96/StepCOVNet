from __future__ import annotations

import contextlib
import io
import json
import pathlib
import subprocess
import tempfile
import unittest
from unittest import mock

from tools.release import workspace_drive_bisync as bisync_mod
from tools.release import workspace_drive_runs as runs_mod
from tools.release import workspace_drive_timer as timer_mod


class WorkspaceDriveBisyncTest(unittest.TestCase):
    def test_build_sync_pairs_and_stable_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "repo"
            state_dir = pathlib.Path(tmp) / "state"
            root.mkdir()
            pairs = bisync_mod.build_sync_pairs(root)
            self.assertEqual(
                [p.name for p in pairs],
                ["agents_evals", "experiments_meta", "logs_agent_evals"],
            )
            self.assertFalse(any("output" in str(p.local_dir) for p in pairs))
            self.assertIn("- .DS_Store", bisync_mod.TEMP_EXCLUDE_FILTERS)

            pair = bisync_mod.SyncPair(
                name="agents_evals",
                local_dir=root / ".agents",
                remote_subpath="agents_evals",
                filters=("+ /rules/evals/**/*.json", "- **"),
            )
            no_filter_pair = bisync_mod.SyncPair(
                name="plain",
                local_dir=root / "plain",
                remote_subpath="plain",
                filters=(),
            )
            self.assertIsNone(
                bisync_mod.write_stable_filters_file(
                    state_dir / "filters", no_filter_pair
                )
            )
            f1 = bisync_mod.write_stable_filters_file(state_dir / "filters", pair)
            assert f1 is not None
            mtime1 = f1.stat().st_mtime_ns
            f2 = bisync_mod.write_stable_filters_file(state_dir / "filters", pair)
            assert f2 is not None
            self.assertEqual(f1, f2)
            self.assertEqual(f2.stat().st_mtime_ns, mtime1)

    def test_sync_pair_validation_dry_run_and_error_branches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            state_dir = root / "state"
            pair = bisync_mod.SyncPair(
                name="agents_evals",
                local_dir=root / ".agents",
                remote_subpath="agents_evals",
                filters=("+ /rules/evals/**/*.json", "- **"),
            )
            no_filter_pair = bisync_mod.SyncPair(
                name="plain",
                local_dir=root / "plain",
                remote_subpath="plain",
                filters=(),
            )

            for bad_kwargs in (
                {"remote_base": "gdrive:Test", "resync": True, "resync_mode": "bogus"},
                {"remote_base": ""},
                {"remote_base": "--force"},
            ):
                with self.assertRaises(ValueError):
                    bisync_mod.sync_pair(
                        pair,
                        rclone_bin="rclone",
                        state_dir=state_dir,
                        **bad_kwargs,  # type: ignore[arg-type]
                    )

            seen_cmds: list[list[str]] = []

            def _fake_run(
                cmd: list[str], **_kwargs: object
            ) -> subprocess.CompletedProcess[str]:
                seen_cmds.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with mock.patch.object(
                bisync_mod.subprocess,
                "run",
                side_effect=_fake_run,
                autospec=True,
            ) as m_run:
                res = bisync_mod.sync_pair(
                    pair,
                    remote_base="gdrive:Test/",
                    rclone_bin="/bin/rclone",
                    state_dir=state_dir,
                    resync=True,
                    resync_mode="newer",
                    verbose=True,
                )
            self.assertEqual(res.returncode, 0)
            self.assertEqual(m_run.call_count, 2)
            self.assertEqual(
                seen_cmds[0], ["/bin/rclone", "mkdir", "gdrive:Test/agents_evals"]
            )
            self.assertIn("--max-lock", seen_cmds[1])
            self.assertIn("--skip-links", seen_cmds[1])
            self.assertIn("--filters-file", seen_cmds[1])
            self.assertIn("-v", seen_cmds[1])

            seen_cmds.clear()
            with mock.patch.object(
                bisync_mod.subprocess,
                "run",
                side_effect=_fake_run,
                autospec=True,
            ):
                res_dry_missing = bisync_mod.sync_pair(
                    no_filter_pair,
                    remote_base="gdrive:Test/ws",
                    rclone_bin="/bin/rclone",
                    state_dir=root / "untouched_state",
                    dry_run=True,
                )
            self.assertEqual(res_dry_missing.returncode, 0)
            self.assertEqual(seen_cmds, [])
            self.assertFalse((root / "untouched_state").exists())

            no_filter_pair.local_dir.mkdir(parents=True)
            with mock.patch.object(
                bisync_mod.subprocess,
                "run",
                side_effect=_fake_run,
                autospec=True,
            ):
                res_dry = bisync_mod.sync_pair(
                    no_filter_pair,
                    remote_base="gdrive:Test/ws",
                    rclone_bin="/bin/rclone",
                    state_dir=root / "untouched_state",
                    dry_run=True,
                )
            self.assertEqual(res_dry.returncode, 0)
            self.assertIn("--dry-run", seen_cmds[0])
            self.assertNotIn("--filters-file", seen_cmds[0])
            self.assertFalse((root / "untouched_state").exists())

            cases = (
                (2, "mkdir boom\n", True, False, (2, "mkdir boom")),
                (3, "", True, False, (3, "")),
                (7, "line1\nfailed\n\n", False, False, (7, "failed")),
                (7, "", False, True, (7, "")),
            )
            for code, stderr, resync_flag, verbose_flag, expected in cases:
                with mock.patch.object(
                    bisync_mod.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess([], code, "", stderr),
                    autospec=True,
                ):
                    got = bisync_mod.sync_pair(
                        pair,
                        remote_base="gdrive:Test",
                        rclone_bin="/bin/rclone",
                        state_dir=state_dir,
                        resync=resync_flag,
                        verbose=verbose_flag,
                    )
                self.assertEqual((got.returncode, got.stderr_tail), expected)

    def test_sync_all_pairs_locks_dry_run_and_partial_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            root = base / "repo"
            state_dir = base / "state"
            root.mkdir()
            lock_path = state_dir / "sync.lock"

            with (
                runs_mod.try_file_lock(lock_path) as first,
                contextlib.redirect_stdout(io.StringIO()) as buf,
            ):
                self.assertTrue(first)
                self.assertEqual(
                    bisync_mod.sync_all_pairs(
                        repo_root=root,
                        rclone_bin="/bin/rclone",
                        state_dir=state_dir,
                    ),
                    (0, []),
                )
                self.assertEqual(
                    bisync_mod.sync_all_pairs(
                        repo_root=root,
                        rclone_bin="/bin/rclone",
                        state_dir=state_dir,
                        fail_if_locked=True,
                    ),
                    (1, []),
                )
            self.assertIn("already running", buf.getvalue())

            with mock.patch.object(
                bisync_mod.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0, "", ""),
                autospec=True,
            ):
                rc_dry, _ = bisync_mod.sync_all_pairs(
                    repo_root=root,
                    rclone_bin="/bin/rclone",
                    home_dir=base,
                    dry_run=True,
                )
            self.assertEqual(rc_dry, 0)
            scoped = timer_mod.default_state_dir(
                repo_root=root,
                remote_base=bisync_mod.DEFAULT_WORKSPACE_REMOTE,
                home_dir=base,
            )
            self.assertFalse((scoped / "status.json").exists())

            responses = [
                subprocess.CompletedProcess([], 0, "", ""),
                subprocess.CompletedProcess([], 4, "", "meta boom\n"),
                subprocess.CompletedProcess([], 0, "", ""),
            ]
            with mock.patch.object(
                bisync_mod.subprocess,
                "run",
                side_effect=responses,
                autospec=True,
            ):
                rc_fail, res_fail = bisync_mod.sync_all_pairs(
                    repo_root=root,
                    rclone_bin="/bin/rclone",
                    state_dir=state_dir,
                )
            self.assertEqual(rc_fail, 1)
            self.assertEqual(len(res_fail), 3)
            status = json.loads((state_dir / "status.json").read_text(encoding="utf-8"))
            self.assertFalse(status["ok"])


if __name__ == "__main__":
    unittest.main()
