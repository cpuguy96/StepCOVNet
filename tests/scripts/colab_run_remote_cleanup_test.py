from __future__ import annotations

import os
import pathlib
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "colab_run_remote.sh"
_SAMPLE_CONFIG = (
    "configs/stage1/itgpt_mert_placement_fraxtil_orig_cosine64_l2_6_10_16_ema.json"
)


def _write_executable(path: pathlib.Path, content: str) -> None:
    """Write an executable script file."""
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class ColabRunRemoteCleanupTests(unittest.TestCase):
    """Tests for stale remote-VM process cleanup on --reuse-session."""

    def test_cleanup_stale_processes_filters_ancestors_and_kills_targets(self) -> None:
        """Scan /proc, protect self+ancestors, and SIGKILL stale runner/train/compile workers."""
        remote_text = _SCRIPT_PATH.read_text(encoding="utf-8")
        match = re.search(
            r"(def _ancestor_pids\(.*?\n    return killed\n)",
            remote_text,
            re.DOTALL,
        )
        self.assertIsNotNone(match)
        assert match is not None
        ns: dict[str, object] = {
            "os": os,
            "pathlib": pathlib,
            "re": re,
            "signal": signal,
            "time": time,
        }
        exec(match.group(1), ns)
        cleanup_fn = ns["_cleanup_stale_processes"]
        assert callable(cleanup_fn)

        with tempfile.TemporaryDirectory() as tmpdir:
            proc_root = pathlib.Path(tmpdir)

            def _mk_proc(pid: int, ppid: int, comm: str, args: list[str]) -> None:
                pdir = proc_root / str(pid)
                pdir.mkdir(parents=True, exist_ok=True)
                (pdir / "stat").write_text(
                    f"{pid} ({comm}) S {ppid} 1 1 0 -1 0\n", encoding="utf-8"
                )
                (pdir / "cmdline").write_bytes(
                    b"\x00".join(a.encode("utf-8") for a in args) + b"\x00"
                )

            # Ancestor chain: 1 -> 10 (shell with ) in comm and train_ in cmdline) -> 20 -> 30 (self)
            _mk_proc(1, 0, "init", ["/sbin/init"])
            _mk_proc(
                10,
                1,
                "bash)wrap",
                ["bash", "-lc", "scripts/train_ancestor.py"],
            )
            _mk_proc(20, 10, "python3", ["python3", "colab_daemon.py"])
            _mk_proc(30, 20, "python3", ["python3", "bootstrap_and_start.py"])

            # Stale targets (killed in priority order: _runner -> train -> compile_worker)
            _mk_proc(
                101,
                1,
                "python3",
                ["python3", "scripts/train_itgpt_placement.py", "--config=c.json"],
            )
            _mk_proc(
                102,
                1,
                "python3",
                ["python3", "/content/StepCOVNet/scripts/train_ddcl_placement.py"],
            )
            _mk_proc(
                103,
                1,
                "python3",
                ["python3", "/content/runs/exp_t4/_runner.py"],
            )
            _mk_proc(
                104,
                1,
                "python3",
                [
                    "python3",
                    "/usr/local/lib/python3.12/dist-packages/torch/_inductor/compile_worker/__main__.py",
                ],
            )
            _mk_proc(
                105,
                1,
                "python3",
                ["python3", "-m", "torch._inductor.compile_worker"],
            )
            # Vanished process between scan and kill
            _mk_proc(106, 1, "python3", ["python3", "scripts/train_selection.py"])
            # Unrelated process (must NOT be killed)
            _mk_proc(200, 1, "jupyter", ["python3", "-m", "jupyter_server"])

            killed_calls: list[tuple[int, int]] = []

            def _fake_kill(pid: int, sig: int) -> None:
                if pid == 106:
                    raise ProcessLookupError("already exited")
                killed_calls.append((pid, sig))

            killed = cleanup_fn(
                proc_root=proc_root,
                self_pid=30,
                kill_fn=_fake_kill,
                wait_timeout_s=0.0,
            )
            killed_pids = [pid for pid, _ in killed]
            self.assertEqual(killed_pids[0], 103)
            self.assertEqual(set(killed_pids), {101, 102, 103, 104, 105})
            self.assertNotIn(10, killed_pids)
            self.assertNotIn(20, killed_pids)
            self.assertNotIn(30, killed_pids)
            self.assertNotIn(200, killed_pids)
            self.assertTrue(all(sig == signal.SIGKILL for _, sig in killed_calls))

    @unittest.skipIf(
        sys.platform == "win32"
        or shutil.which("bash") is None
        or shutil.which("timeout") is None,
        "POSIX bash and timeout required",
    )
    def test_reuse_session_passes_cleanup_env_only_for_non_attach(self) -> None:
        """Pass STEPCOVNET_REUSE_SESSION=1 on --reuse-session/auto-reuse and 0 on fresh VM."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            exec_log = tmp / "exec_args.log"
            run_name = f"test-reuse-{os.getpid()}"

            _write_executable(
                bin_dir / "colab",
                "#!/usr/bin/env bash\n"
                "while [[ $# -gt 0 ]]; do\n"
                '  case "$1" in\n'
                "    --auth|--config) shift 2 ;;\n"
                "    *) break ;;\n"
                "  esac\n"
                "done\n"
                'cmd="${1:-}"\n'
                "shift || true\n"
                'case "$cmd" in\n'
                '  status) if [[ "${MOCK_ACTIVE:-0}" == "1" ]]; then echo "test-s"; exit 0; fi; echo "not found"; exit 1 ;;\n'
                "  new|upload|stop) exit 0 ;;\n"
                "  download) exit 9 ;;\n"
                "  exec)\n"
                '    printf "%s\\n" "$*" >> "$TEST_EXEC_LOG"\n'
                '    if [[ "$*" == *bootstrap_and_start.py* ]]; then\n'
                "      exit 0\n"
                "    fi\n"
                '    echo \'__POLL_HEADER__{"state":"done","rc":0,"offset":0,"tb":0}\'\n'
                "    exit 0\n"
                "    ;;\n"
                "  *) exit 0 ;;\n"
                "esac\n",
            )
            _write_executable(bin_dir / "rclone", "#!/usr/bin/env bash\nexit 0\n")

            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["TEST_EXEC_LOG"] = str(exec_log)

            try:
                common_args = [
                    "bash",
                    str(_SCRIPT_PATH),
                    "--session",
                    "test-s",
                    "--run-name",
                    run_name,
                    "--config",
                    _SAMPLE_CONFIG,
                    "--archive-models",
                    "none",
                    "--poll-interval",
                    "0",
                    "--keep",
                ]
                subprocess.run(
                    [*common_args, "--reuse-session"],
                    cwd=_REPO_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                reuse_lines = [
                    ln
                    for ln in exec_log.read_text(encoding="utf-8").splitlines()
                    if "bootstrap_and_start.py" in ln
                ]
                self.assertEqual(len(reuse_lines), 1)
                self.assertIn("STEPCOVNET_REUSE_SESSION=1", reuse_lines[0])

                exec_log.write_text("", encoding="utf-8")
                env_auto = env.copy()
                env_auto["MOCK_ACTIVE"] = "1"
                subprocess.run(
                    common_args,
                    cwd=_REPO_ROOT,
                    env=env_auto,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                auto_lines = [
                    ln
                    for ln in exec_log.read_text(encoding="utf-8").splitlines()
                    if "bootstrap_and_start.py" in ln
                ]
                self.assertEqual(len(auto_lines), 1)
                self.assertIn("STEPCOVNET_REUSE_SESSION=1", auto_lines[0])

                exec_log.write_text("", encoding="utf-8")
                subprocess.run(
                    [*common_args, "--allow-no-datasets"],
                    cwd=_REPO_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                fresh_lines = [
                    ln
                    for ln in exec_log.read_text(encoding="utf-8").splitlines()
                    if "bootstrap_and_start.py" in ln
                ]
                self.assertEqual(len(fresh_lines), 1)
                self.assertIn("STEPCOVNET_REUSE_SESSION=0", fresh_lines[0])

                exec_log.write_text("", encoding="utf-8")
                subprocess.run(
                    [*common_args, "--reuse-session", "--attach"],
                    cwd=_REPO_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                attach_lines = [
                    ln
                    for ln in exec_log.read_text(encoding="utf-8").splitlines()
                    if "bootstrap_and_start.py" in ln
                ]
                self.assertEqual(attach_lines, [])
            finally:
                shutil.rmtree(
                    _REPO_ROOT / "experiments" / "colab" / run_name,
                    ignore_errors=True,
                )
