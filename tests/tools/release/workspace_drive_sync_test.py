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
    def test_build_sync_pairs_excludes_output_and_rejects_symlink_escapes(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            root = base / "repo"
            outside = base / "outside"
            root.mkdir()
            outside.mkdir()
            pairs = sync_mod.build_sync_pairs(root)
            self.assertEqual(
                [p.name for p in pairs],
                ["agents_evals", "experiments_meta", "logs_agent_evals"],
            )
            self.assertFalse(any("output" in str(p.local_dir) for p in pairs))
            self.assertTrue(sync_mod._repo_root().is_dir())

            # Symlink escaping repo, targeting output/, or symlinked ancestor rejected.
            (root / "output").mkdir()
            bad_out = root / "bad_out"
            bad_out.symlink_to(root / "output")
            with self.assertRaises(ValueError):
                sync_mod._assert_safe_local_root(bad_out, repo_root=root)

            bad_ext = root / "bad_ext"
            bad_ext.symlink_to(outside)
            with self.assertRaises(ValueError):
                sync_mod._assert_safe_local_root(bad_ext, repo_root=root)
            with self.assertRaises(ValueError):
                sync_mod._assert_safe_local_root(bad_ext, repo_root=None)

            # Nested symlink inside repo (points inside repo) rejected for bisync roots.
            (root / "real_dir").mkdir()
            (root / "sym_parent").symlink_to(root / "real_dir")
            with self.assertRaises(ValueError):
                sync_mod._assert_safe_local_root(
                    root / "sym_parent" / "meta", repo_root=root
                )

            # experiments/colab may symlink to a sibling .../colab mirror, not elsewhere.
            sibling_colab = base / "win_mirror" / "colab"
            sibling_colab.mkdir(parents=True)
            (root / "experiments").mkdir()
            (root / "experiments" / "colab").symlink_to(sibling_colab)
            sync_mod._assert_safe_local_root(
                root / "experiments" / "colab",
                repo_root=root,
                allow_external_colab_symlink=True,
            )
            (root / "experiments" / "colab").unlink()
            (root / "experiments" / "colab").symlink_to(outside)
            with self.assertRaises(ValueError):
                sync_mod._assert_safe_local_root(
                    root / "experiments" / "colab",
                    repo_root=root,
                    allow_external_colab_symlink=True,
                )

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

            # Populate repo_a with tracked .agents files, evals, temp junk, meta, logs, output/.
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

            # Fresh repo_b pulls all 3 pairs on initial resync without touching output/.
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

            # Edit on repo_b -> normal --sync pushes -> repo_a --sync pulls update.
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

            # Push runs: skips empty nested subdirs, rejects symlinked run dirs,
            # excludes *.tmp*, and resumes partial runs recorded in in-progress state.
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

            # Mark partial_run as interrupted so push resumes it cleanly, then verify cleared.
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
            # Second push prunes stale deleted_stale_run entry too.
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

    def test_filters_file_stability_and_sync_pair_error_branches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            state_dir = root / "state"
            pair = sync_mod.SyncPair(
                name="agents_evals",
                local_dir=root / ".agents",
                remote_subpath="agents_evals",
                filters=("+ /rules/evals/**/*.json", "- **"),
            )
            no_filter_pair = sync_mod.SyncPair(
                name="plain",
                local_dir=root / "plain",
                remote_subpath="plain",
                filters=(),
            )
            self.assertIsNone(
                sync_mod._write_stable_filters_file(
                    state_dir / "filters", no_filter_pair
                )
            )
            f1 = sync_mod._write_stable_filters_file(state_dir / "filters", pair)
            assert f1 is not None
            mtime1 = f1.stat().st_mtime_ns
            f2 = sync_mod._write_stable_filters_file(state_dir / "filters", pair)
            assert f2 is not None
            self.assertEqual(f1, f2)
            self.assertEqual(f2.stat().st_mtime_ns, mtime1)

            with self.assertRaises(ValueError):
                sync_mod.sync_pair(
                    pair,
                    remote_base="gdrive:Test",
                    rclone_bin="rclone",
                    state_dir=state_dir,
                    resync=True,
                    resync_mode="bogus",
                )
            with self.assertRaises(ValueError):
                sync_mod.sync_pair(
                    pair,
                    remote_base="",
                    rclone_bin="rclone",
                    state_dir=state_dir,
                )
            with self.assertRaises(ValueError):
                sync_mod.sync_pair(
                    pair,
                    remote_base="--force",
                    rclone_bin="rclone",
                    state_dir=state_dir,
                )

            seen_cmds: list[list[str]] = []

            def _fake_run(
                cmd: list[str], **_kwargs: object
            ) -> subprocess.CompletedProcess[str]:
                seen_cmds.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with mock.patch.object(
                sync_mod.subprocess, "run", side_effect=_fake_run, autospec=True
            ):
                res = sync_mod.sync_pair(
                    pair,
                    remote_base="gdrive:Test/",
                    rclone_bin="/bin/rclone",
                    state_dir=state_dir,
                    resync=True,
                    resync_mode="newer",
                    verbose=True,
                )
            self.assertEqual(res.returncode, 0)
            self.assertEqual(
                seen_cmds[0], ["/bin/rclone", "mkdir", "gdrive:Test/agents_evals"]
            )
            self.assertIn("--max-lock", seen_cmds[1])
            self.assertIn("--skip-links", seen_cmds[1])
            self.assertIn("--filters-file", seen_cmds[1])
            self.assertIn("-v", seen_cmds[1])

            # Dry-run on missing local dir skips rclone cleanly without creating dirs;
            # dry-run on existing dir invokes rclone using an isolated temp workdir.
            seen_cmds.clear()
            with mock.patch.object(
                sync_mod.subprocess, "run", side_effect=_fake_run, autospec=True
            ):
                res_dry_missing = sync_mod.sync_pair(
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
                sync_mod.subprocess, "run", side_effect=_fake_run, autospec=True
            ):
                res_dry = sync_mod.sync_pair(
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

            with mock.patch.object(
                sync_mod.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 2, "", "mkdir boom\n"),
                autospec=True,
            ):
                res_mk = sync_mod.sync_pair(
                    pair,
                    remote_base="gdrive:Test",
                    rclone_bin="/bin/rclone",
                    state_dir=state_dir,
                    resync=True,
                )
            self.assertEqual((res_mk.returncode, res_mk.stderr_tail), (2, "mkdir boom"))

            with mock.patch.object(
                sync_mod.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 3, "", ""),
                autospec=True,
            ):
                res_empty = sync_mod.sync_pair(
                    pair,
                    remote_base="gdrive:Test",
                    rclone_bin="/bin/rclone",
                    state_dir=state_dir,
                    resync=True,
                )
            self.assertEqual((res_empty.returncode, res_empty.stderr_tail), (3, ""))

            with mock.patch.object(
                sync_mod.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    [], 7, "", "line1\nfailed\n\n"
                ),
                autospec=True,
            ):
                res_fail = sync_mod.sync_pair(
                    pair,
                    remote_base="gdrive:Test",
                    rclone_bin="/bin/rclone",
                    state_dir=state_dir,
                )
            self.assertEqual((res_fail.returncode, res_fail.stderr_tail), (7, "failed"))

            with mock.patch.object(
                sync_mod.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 7, "", ""),
                autospec=True,
            ):
                res_vfail = sync_mod.sync_pair(
                    pair,
                    remote_base="gdrive:Test",
                    rclone_bin="/bin/rclone",
                    state_dir=state_dir,
                    verbose=True,
                )
            self.assertEqual((res_vfail.returncode, res_vfail.stderr_tail), (7, ""))

    def test_locks_windows_msvcrt_path_and_sync_all_branches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            root = base / "repo"
            state_dir = base / "state"
            root.mkdir()
            lock_path = state_dir / "sync.lock"

            # POSIX contention: fail_if_locked=False -> 0; fail_if_locked=True -> 1.
            with (
                sync_mod._try_file_lock(lock_path) as first,
                contextlib.redirect_stdout(io.StringIO()) as buf,
            ):
                self.assertTrue(first)
                self.assertEqual(
                    sync_mod.sync_all_pairs(
                        repo_root=root, rclone_bin="/bin/rclone", state_dir=state_dir
                    ),
                    (0, []),
                )
                self.assertEqual(
                    sync_mod.sync_all_pairs(
                        repo_root=root,
                        rclone_bin="/bin/rclone",
                        state_dir=state_dir,
                        fail_if_locked=True,
                    ),
                    (1, []),
                )
            self.assertIn("already running", buf.getvalue())

            # Windows msvcrt fallback: both acquired and contended paths.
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
                sync_mod.importlib,
                "import_module",
                side_effect=_fake_import,
                autospec=True,
            ):
                with sync_mod._try_file_lock(lock_path) as acquired:
                    self.assertTrue(acquired)
                with sync_mod._try_file_lock(lock_path) as contended:
                    self.assertFalse(contended)
            self.assertEqual(lock_calls, [2, 0, 2])

            # Dry-run uses scoped default_state_dir and skips status.json.
            with mock.patch.object(
                sync_mod.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0, "", ""),
                autospec=True,
            ):
                rc_dry, _ = sync_mod.sync_all_pairs(
                    repo_root=root,
                    rclone_bin="/bin/rclone",
                    home_dir=base,
                    dry_run=True,
                )
            self.assertEqual(rc_dry, 0)
            scoped = timer_mod.default_state_dir(
                repo_root=root,
                remote_base=sync_mod.DEFAULT_WORKSPACE_REMOTE,
                home_dir=base,
            )
            self.assertFalse((scoped / "status.json").exists())

            # Partial failure writes status.json ok=False.
            responses = [
                subprocess.CompletedProcess([], 0, "", ""),
                subprocess.CompletedProcess([], 4, "", "meta boom\n"),
                subprocess.CompletedProcess([], 0, "", ""),
            ]
            with mock.patch.object(
                sync_mod.subprocess, "run", side_effect=responses, autospec=True
            ):
                rc_fail, res_fail = sync_mod.sync_all_pairs(
                    repo_root=root, rclone_bin="/bin/rclone", state_dir=state_dir
                )
            self.assertEqual(rc_fail, 1)
            status = json.loads((state_dir / "status.json").read_text(encoding="utf-8"))
            self.assertFalse(status["ok"])
            with contextlib.redirect_stdout(io.StringIO()) as out:
                sync_mod._print_sync_results(res_fail)
            self.assertIn("ERR(4)", out.getvalue())
            self.assertIn("-- meta boom", out.getvalue())

    def test_push_runs_errors_lock_and_corrupt_progress_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = pathlib.Path(tmp)
            root = base / "repo"
            state_dir = base / "state"
            root.mkdir()

            # Corrupt and non-list in-progress files fall back safely to empty set.
            prog = state_dir / "push_runs_in_progress.json"
            self.assertEqual(sync_mod._load_in_progress_runs(prog), set())
            timer_mod.atomic_write_text(prog, "{bad")
            self.assertEqual(sync_mod._load_in_progress_runs(prog), set())
            timer_mod.atomic_write_text(prog, json.dumps({"not": "a list"}))
            self.assertEqual(sync_mod._load_in_progress_runs(prog), set())

            self.assertEqual(
                sync_mod.list_missing_local_runs(
                    repo_root=root, runs_remote="gdrive:Runs", rclone_bin="/bin/rclone"
                ),
                [],
            )
            run_dir = root / "experiments" / "colab" / "r1"
            run_dir.mkdir(parents=True)
            (run_dir / "w.pt").write_bytes(b"x")

            with (
                mock.patch.object(
                    sync_mod.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess([], 1, "", "lsf err"),
                    autospec=True,
                ),
                self.assertRaises(RuntimeError),
            ):
                sync_mod.list_missing_local_runs(
                    repo_root=root, runs_remote="gdrive:Runs", rclone_bin="/bin/rclone"
                )

            # Lock contention skips cleanly.
            with sync_mod._try_file_lock(state_dir / "push_runs.lock"):
                self.assertEqual(
                    sync_mod.push_missing_local_runs(
                        repo_root=root,
                        runs_remote="gdrive:Runs",
                        rclone_bin="/bin/rclone",
                        state_dir=state_dir,
                    ),
                    0,
                )

            # Dry-run & failure branches.
            seen: list[list[str]] = []

            def _dry_and_fail(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                seen.append(list(cmd))
                if cmd[1] == "lsf":
                    return subprocess.CompletedProcess(cmd, 0, "", "")
                return subprocess.CompletedProcess(cmd, 0 if "--dry-run" in cmd else 6)

            with mock.patch.object(
                sync_mod.subprocess, "run", side_effect=_dry_and_fail, autospec=True
            ):
                self.assertEqual(
                    sync_mod.push_missing_local_runs(
                        repo_root=root,
                        runs_remote="gdrive:Runs",
                        rclone_bin="/bin/rclone",
                        home_dir=base,
                        dry_run=True,
                    ),
                    0,
                )
                self.assertEqual(
                    sync_mod.push_missing_local_runs(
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
            # Failed run remains tracked in in_progress so next run resumes it.
            self.assertEqual(sync_mod._load_in_progress_runs(prog), {"r1"})

            # Cover non-dir, symlinked dir, already-remote, empty-dir, successful
            # resume/completion, and stale in-progress cleanup without requiring rclone.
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
                sync_mod.subprocess, "run", side_effect=_lsf_and_ok, autospec=True
            ):
                missing = sync_mod.list_missing_local_runs(
                    repo_root=root,
                    runs_remote="gdrive:Runs",
                    rclone_bin="/bin/rclone",
                    in_progress={"r1"},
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
                self.assertEqual(sync_mod._load_in_progress_runs(prog), set())

            # Stale in_progress entry for a deleted/empty local run is cleared on no-op.
            timer_mod.atomic_write_text(prog, json.dumps(["r_empty"]))
            with mock.patch.object(
                sync_mod.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0, "r1/\nr_done/\n", ""),
                autospec=True,
            ) as mock_noop_run:
                self.assertEqual(
                    sync_mod.push_missing_local_runs(
                        repo_root=root,
                        runs_remote="gdrive:Runs",
                        rclone_bin="/bin/rclone",
                        state_dir=state_dir,
                    ),
                    0,
                )
                self.assertEqual(mock_noop_run.call_count, 1)
            self.assertEqual(sync_mod._load_in_progress_runs(prog), set())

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
                # --status, --install-timer (unavailable -> 1, ok -> 0), --uninstall-timer.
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

                # --push-local-runs & default --sync using real stub rclone binary.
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

                # --init without hooks fails cleanly.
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

                # --init --dry-run creates NO state_dir and mutates neither hooks nor git config.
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

                # Add real tracked pre-push hook so real ensure_hooks_installed succeeds.
                hook = root / "scripts" / "git_hooks" / "pre-push"
                hook.parent.mkdir(parents=True)
                hook.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

                # --init with failing rclone exits 1 and mutates neither hooksPath nor driveSync.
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
                cfg_after_fail = subprocess.run(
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
                self.assertNotEqual(cfg_after_fail.returncode, 0)
                hooks_after_fail = subprocess.run(
                    [
                        "git",
                        "-C",
                        str(root),
                        "config",
                        "--local",
                        "--get",
                        "core.hooksPath",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(hooks_after_fail.returncode, 0)

                # --init missing scripts/sync_generation_models.py exits 1.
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

                # --init when git config writes fail (non-git dir with hook file) exits 1.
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

                # --init when driveSync git config write fails after hooks install exits 1.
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

                # Create stub sync_generation_models.py that fails then succeeds.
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
                # --init with unavailable systemctl fails non-zero unless --skip-timer.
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

                # --init --skip-timer with rclone discovered via PATH (no --rclone-bin)
                # succeeds and really sets git config!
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

                # --init with working systemctl installs timer with --rclone-bin and exits 0.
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
