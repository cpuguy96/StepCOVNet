from __future__ import annotations

import os
import pathlib
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "colab_run_remote.sh"
_SAMPLE_CONFIG = (
    "configs/stage1/itgpt_mert_placement_fraxtil_orig_cosine64_l2_6_10_16_ema.json"
)


def _write_executable(path: pathlib.Path, content: str) -> None:
    """Write an executable script file.

    Args:
        path: Destination path for the executable script.
        content: Script contents to write.
    """
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class ColabRunRemoteTests(unittest.TestCase):
    """Tests for provisioning timeout and colab.log diagnostic output."""

    def test_script_installs_fla_core_on_sm75_64kib_optin(self) -> None:
        """Execute embedded fla-core probe against fake CUDA/importlib/pip stubs."""
        import textwrap
        import types

        text = _SCRIPT_PATH.read_text(encoding="utf-8")
        marker = (
            '    if importlib.util.find_spec("fla") is None'
            ' or importlib.util.find_spec("einops") is None:'
        )
        end_marker = "\nexcept (FileNotFoundError, subprocess.CalledProcessError):"
        self.assertIn(marker, text)
        start_idx = text.index(marker)
        end_idx = text.index(end_marker, start_idx)
        snippet = textwrap.dedent(text[start_idx:end_idx])

        def _run_probe(
            smem_bytes: int,
            *,
            has_fla: bool,
            has_einops: bool,
        ) -> list[list[str]]:
            calls: list[list[str]] = []
            present = {
                name
                for name, flag in (("fla", has_fla), ("einops", has_einops))
                if flag
            }
            fake_importlib = types.SimpleNamespace(
                util=types.SimpleNamespace(
                    find_spec=lambda name: object() if name in present else None
                )
            )
            fake_subprocess = types.SimpleNamespace(
                run=lambda cmd, **_kw: calls.append(list(cmd))
            )
            fake_torch = types.SimpleNamespace(
                cuda=types.SimpleNamespace(
                    is_available=lambda: True,
                    get_device_properties=lambda _idx: types.SimpleNamespace(
                        shared_memory_per_block_optin=smem_bytes
                    ),
                )
            )
            orig_torch = sys.modules.get("torch")
            sys.modules["torch"] = fake_torch  # type: ignore[assignment]
            try:
                exec(
                    snippet,
                    {"importlib": fake_importlib, "subprocess": fake_subprocess},
                )
            finally:
                if orig_torch is None:
                    sys.modules.pop("torch", None)
                else:
                    sys.modules["torch"] = orig_torch
            return calls

        self.assertEqual(
            _run_probe(65536, has_fla=False, has_einops=True),
            [["pip", "install", "-q", "--no-deps", "fla-core==0.6.1"]],
        )
        self.assertEqual(
            _run_probe(65536, has_fla=False, has_einops=False),
            [["pip", "install", "-q", "--no-deps", "fla-core==0.6.1", "einops"]],
        )
        self.assertEqual(_run_probe(49152, has_fla=False, has_einops=False), [])
        self.assertEqual(
            _run_probe(65536, has_fla=True, has_einops=False),
            [["pip", "install", "-q", "--no-deps", "einops"]],
        )
        self.assertEqual(_run_probe(65536, has_fla=True, has_einops=True), [])

    def test_script_sets_default_provision_timeout_high_mem_and_redacts_tokens(
        self,
    ) -> None:
        """Verify 240s timeout, --high-mem default, flags, and token redaction."""
        text = _SCRIPT_PATH.read_text(encoding="utf-8")
        self.assertIn('PROVISION_TIMEOUT="${COLAB_PROVISION_TIMEOUT:-240}"', text)
        self.assertIn('--provision-timeout) PROVISION_TIMEOUT="$2"; shift 2 ;;', text)
        self.assertIn('HIGH_MEM="${COLAB_HIGH_MEM:-1}"', text)
        self.assertIn('--standard-mem) HIGH_MEM="0"; shift ;;', text)
        self.assertIn("Bearer REDACTED", text)
        self.assertIn("token=REDACTED", text)
        self.assertIn('env.setdefault("STEPCOVNET_AUX_CACHE_DIR"', text)

    @unittest.skipIf(
        sys.platform == "win32"
        or shutil.which("bash") is None
        or shutil.which("timeout") is None,
        "POSIX bash and timeout required",
    )
    def test_provision_timeout_surfaces_redacted_colab_log_diagnostics(self) -> None:
        """Timeout during colab new exits 124 and prints redacted diagnostics."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            log_file = tmp / "colab.log"
            log_file.write_text("2026-01-01 ERROR - stale old line\n", encoding="utf-8")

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
                'case "$cmd" in\n'
                '  status) echo "not found"; exit 1 ;;\n'
                "  stop) exit 0 ;;\n"
                "  new)\n"
                '    cat >> "$COLAB_LOG_FILE" <<EOF\n'
                "2026-11-28 colab_cli.client - DEBUG - Response: 503 Service Unavailable\n"
                "2026-11-28 colab_cli.client - WARNING - Assignment request failed; retrying in 10s\n"
                "2026-11-28 colab_cli.client - ERROR - authorization: Bearer super-secret-tok\n"
                "EOF\n"
                "    sleep 0.3\n"
                "    ;;\n"
                "  *) exit 0 ;;\n"
                "esac\n",
            )
            _write_executable(bin_dir / "rclone", "#!/usr/bin/env bash\nexit 0\n")

            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["COLAB_LOG_FILE"] = str(log_file)

            proc = subprocess.run(
                [
                    "bash",
                    str(_SCRIPT_PATH),
                    "--session",
                    "test-s",
                    "--gpu",
                    "T4",
                    "--run-name",
                    "test-r",
                    "--config",
                    _SAMPLE_CONFIG,
                    "--allow-no-datasets",
                    "--provision-timeout",
                    "0.1",
                ],
                cwd=_REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )

            self.assertEqual(proc.returncode, 124, msg=proc.stderr)
            self.assertIn("timed out after 0.1s", proc.stderr)
            self.assertIn("503 Service Unavailable", proc.stderr)
            self.assertIn("Assignment request failed", proc.stderr)
            self.assertIn("Bearer REDACTED", proc.stderr)
            self.assertNotIn("super-secret-tok", proc.stderr)
            self.assertNotIn("stale old line", proc.stderr)

    @unittest.skipIf(
        sys.platform == "win32"
        or shutil.which("bash") is None
        or shutil.which("timeout") is None,
        "POSIX bash and timeout required",
    )
    def test_provision_failure_surfaces_nonzero_exit_and_diagnostics(self) -> None:
        """Non-124 failure during colab new propagates exit code and diagnostics."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            log_file = tmp / "colab.log"
            log_file.write_text("2026-01-01 ERROR - stale old line\n", encoding="utf-8")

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
                'case "$cmd" in\n'
                '  status) echo "not found"; exit 1 ;;\n'
                "  stop) exit 0 ;;\n"
                "  new)\n"
                '    echo "2026-11-28 colab_cli - ERROR - Quota exceeded" >> "$COLAB_LOG_FILE"\n'
                "    exit 2\n"
                "    ;;\n"
                "  *) exit 0 ;;\n"
                "esac\n",
            )
            _write_executable(bin_dir / "rclone", "#!/usr/bin/env bash\nexit 0\n")

            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["COLAB_LOG_FILE"] = str(log_file)

            proc = subprocess.run(
                [
                    "bash",
                    str(_SCRIPT_PATH),
                    "--session",
                    "test-s",
                    "--gpu",
                    "T4",
                    "--run-name",
                    "test-r",
                    "--config",
                    _SAMPLE_CONFIG,
                    "--allow-no-datasets",
                    "--provision-timeout",
                    "5",
                ],
                cwd=_REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )

            self.assertEqual(proc.returncode, 2, msg=proc.stderr)
            self.assertIn("failed (exit 2)", proc.stderr)
            self.assertIn("Quota exceeded", proc.stderr)
            self.assertNotIn("timed out", proc.stderr)
            self.assertNotIn("stale old line", proc.stderr)

    @unittest.skipIf(
        sys.platform == "win32"
        or shutil.which("bash") is None
        or shutil.which("timeout") is None,
        "POSIX bash and timeout required",
    )
    def test_high_mem_default_and_standard_mem_opt_out(self) -> None:
        """Pass --high-mem by default to colab new unless --standard-mem is set."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            args_file = tmp / "new_args.txt"
            log_file = tmp / "colab.log"
            log_file.write_text("", encoding="utf-8")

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
                'case "$cmd" in\n'
                '  status) echo "not found"; exit 1 ;;\n'
                "  stop) exit 0 ;;\n"
                "  new)\n"
                '    printf "%s\\n" "$@" > "$COLAB_NEW_ARGS_FILE"\n'
                "    exit 2\n"
                "    ;;\n"
                "  *) exit 0 ;;\n"
                "esac\n",
            )
            _write_executable(bin_dir / "rclone", "#!/usr/bin/env bash\nexit 0\n")

            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["COLAB_LOG_FILE"] = str(log_file)
            env["COLAB_NEW_ARGS_FILE"] = str(args_file)

            base_cmd = [
                "bash",
                str(_SCRIPT_PATH),
                "--session",
                "test-s",
                "--gpu",
                "T4",
                "--run-name",
                "test-r",
                "--config",
                _SAMPLE_CONFIG,
                "--allow-no-datasets",
            ]

            proc_default = subprocess.run(
                base_cmd,
                cwd=_REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_default.returncode, 2, msg=proc_default.stderr)
            self.assertIn(
                "--high-mem", args_file.read_text(encoding="utf-8").splitlines()
            )

            proc_std = subprocess.run(
                [*base_cmd, "--standard-mem"],
                cwd=_REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_std.returncode, 2, msg=proc_std.stderr)
            self.assertNotIn(
                "--high-mem", args_file.read_text(encoding="utf-8").splitlines()
            )

    def test_live_tensorboard_sync_is_opt_in(self) -> None:
        """Verify live TensorBoard syncing defaults off and is gated by --live-tb."""
        text = _SCRIPT_PATH.read_text(encoding="utf-8")
        self.assertIn('LIVE_TB="${COLAB_LIVE_TB:-0}"', text)
        self.assertIn('--live-tb) LIVE_TB="1"; shift ;;', text)
        self.assertGreaterEqual(text.count('if [[ "$LIVE_TB" == "1" ]]'), 2)

    @unittest.skipIf(
        sys.platform == "win32"
        or shutil.which("bash") is None
        or shutil.which("timeout") is None,
        "POSIX bash and timeout required",
    )
    def test_fallback_standard_mem_retries_same_gpu_on_503_only_when_opted_in(
        self,
    ) -> None:
        """Retry same GPU without --high-mem on 503 only when --fallback-standard-mem is set."""
        text = _SCRIPT_PATH.read_text(encoding="utf-8")
        self.assertIn('FALLBACK_STANDARD_MEM="${COLAB_FALLBACK_STANDARD_MEM:-0}"', text)
        self.assertIn(
            '--fallback-standard-mem) FALLBACK_STANDARD_MEM="1"; shift ;;', text
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            calls_file = tmp / "new_calls.txt"
            log_file = tmp / "colab.log"
            log_file.write_text("", encoding="utf-8")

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
                '  status) echo "not found"; exit 1 ;;\n'
                "  stop) exit 0 ;;\n"
                "  new)\n"
                '    printf "%s\\n" "$*" >> "$COLAB_NEW_CALLS_FILE"\n'
                '    if [[ "${COLAB_FAIL_MODE:-503}" == "quota" ]]; then\n'
                '      echo "2026-11-29 colab_cli - ERROR - Quota exceeded" >> "$COLAB_LOG_FILE"\n'
                "      exit 2\n"
                "    fi\n"
                '    if [[ "$*" == *"--high-mem"* ]]; then\n'
                '      echo "2026-11-29 colab_cli - DEBUG - Response: 503 Service Unavailable" >> "$COLAB_LOG_FILE"\n'
                "      exit 2\n"
                "    fi\n"
                "    exit 0\n"
                "    ;;\n"
                "  upload)\n"
                "    exit 9\n"
                "    ;;\n"
                "  *) exit 0 ;;\n"
                "esac\n",
            )
            _write_executable(bin_dir / "rclone", "#!/usr/bin/env bash\nexit 0\n")

            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["COLAB_LOG_FILE"] = str(log_file)
            env["COLAB_NEW_CALLS_FILE"] = str(calls_file)

            base_cmd = [
                "bash",
                str(_SCRIPT_PATH),
                "--session",
                "test-s",
                "--gpu",
                "L4",
                "--run-name",
                "test-r",
                "--config",
                _SAMPLE_CONFIG,
                "--allow-no-datasets",
                "--provision-timeout",
                "5",
            ]

            # 1) Default (flag off): fails once on 503 without retrying standard-mem.
            calls_file.write_text("", encoding="utf-8")
            proc_off = subprocess.run(
                base_cmd,
                cwd=_REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_off.returncode, 2, msg=proc_off.stderr)
            off_calls = calls_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(off_calls), 1)
            self.assertIn("--high-mem", off_calls[0])

            # 2) Opt-in flag on + 503: retries same GPU without --high-mem and proceeds to upload (rc 9).
            calls_file.write_text("", encoding="utf-8")
            proc_on = subprocess.run(
                [*base_cmd, "--fallback-standard-mem"],
                cwd=_REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_on.returncode, 9, msg=proc_on.stderr)
            self.assertIn("retrying with --standard-mem", proc_on.stderr)
            on_calls = calls_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(on_calls), 2)
            self.assertIn("--gpu L4 --high-mem", on_calls[0])
            self.assertIn("--gpu L4", on_calls[1])
            self.assertNotIn("--high-mem", on_calls[1])

            # 3) Opt-in flag on + non-503 failure: does NOT retry.
            calls_file.write_text("", encoding="utf-8")
            env_quota = env.copy()
            env_quota["COLAB_FAIL_MODE"] = "quota"
            proc_quota = subprocess.run(
                [*base_cmd, "--fallback-standard-mem"],
                cwd=_REPO_ROOT,
                env=env_quota,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_quota.returncode, 2, msg=proc_quota.stderr)
            quota_calls = calls_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(quota_calls), 1)

    @unittest.skipIf(
        sys.platform == "win32"
        or shutil.which("bash") is None
        or shutil.which("timeout") is None,
        "POSIX bash and timeout required",
    )
    def test_tpu_flag_passes_tpu_and_omits_gpu_and_high_mem(self) -> None:
        """Verify --tpu passes --tpu <VARIANT> without --gpu or --high-mem."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            calls_file = tmp / "new_calls.txt"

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
                '  status) echo "not found"; exit 1 ;;\n'
                "  stop) exit 0 ;;\n"
                "  new)\n"
                '    printf "%s\\n" "$*" >> "$COLAB_NEW_CALLS_FILE"\n'
                "    exit 0\n"
                "    ;;\n"
                "  upload) exit 9 ;;\n"
                "  *) exit 0 ;;\n"
                "esac\n",
            )
            _write_executable(bin_dir / "rclone", "#!/usr/bin/env bash\nexit 0\n")

            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["COLAB_NEW_CALLS_FILE"] = str(calls_file)

            proc = subprocess.run(
                [
                    "bash",
                    str(_SCRIPT_PATH),
                    "--session",
                    "test-tpu",
                    "--tpu",
                    "V5E1",
                    "--run-name",
                    "test-r",
                    "--config",
                    _SAMPLE_CONFIG,
                    "--allow-no-datasets",
                    "--provision-timeout",
                    "5",
                ],
                cwd=_REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 9, msg=proc.stderr)
            calls = calls_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(calls), 1)
            self.assertIn("--tpu V5E1", calls[0])
            self.assertNotIn("--gpu", calls[0])
            self.assertNotIn("--high-mem", calls[0])

    def test_idle_timeout_validation_a100_default_and_xla_cache(self) -> None:
        """Verify --idle-timeout reaper, A100 standard-mem default, and XLA cache wiring."""
        text = _SCRIPT_PATH.read_text(encoding="utf-8")
        self.assertIn("IDLE_TIMEOUT_MIN=", text)
        self.assertIn("cancel_idle_reaper", text)
        self.assertIn("XLA_PERSISTENT_CACHE_PATH", text)
        self.assertIn("STEPCOVNET_TPU_DEFER_AND_FUSE", text)
        self.assertIn("TORCH_TPU_DEFER_AND_FUSE", text)
        self.assertIn('HIGH_MEM="0"', text)
        if (
            sys.platform == "win32"
            or shutil.which("bash") is None
            or shutil.which("timeout") is None
        ):
            return

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            calls_file = tmp / "colab_new_calls.txt"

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
                '  status) echo "not found"; exit 1 ;;\n'
                "  stop) exit 0 ;;\n"
                "  new)\n"
                '    printf "%s\\n" "$*" >> "$COLAB_NEW_CALLS_FILE"\n'
                "    exit 0\n"
                "    ;;\n"
                "  upload) exit 9 ;;\n"
                "  *) exit 0 ;;\n"
                "esac\n",
            )
            _write_executable(bin_dir / "rclone", "#!/usr/bin/env bash\nexit 0\n")

            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["COLAB_NEW_CALLS_FILE"] = str(calls_file)

            bad = subprocess.run(
                [
                    "bash",
                    str(_SCRIPT_PATH),
                    "--session",
                    "test-s",
                    "--run-name",
                    "test-r",
                    "--config",
                    _SAMPLE_CONFIG,
                    "--idle-timeout",
                    "abc",
                ],
                cwd=_REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bad.returncode, 1)
            self.assertIn("--idle-timeout", bad.stderr)

            proc = subprocess.run(
                [
                    "bash",
                    str(_SCRIPT_PATH),
                    "--session",
                    "test-a100",
                    "--gpu",
                    "A100",
                    "--run-name",
                    "test-r",
                    "--config",
                    _SAMPLE_CONFIG,
                    "--allow-no-datasets",
                    "--provision-timeout",
                    "5",
                ],
                cwd=_REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 9, msg=proc.stderr)
            calls = calls_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(calls), 1)
            self.assertIn("--gpu A100", calls[0])
            self.assertNotIn("--high-mem", calls[0])

    def test_small_npz_archived_and_auto_downloaded_without_download_all(self) -> None:
        """Archive and pack <=25 MiB .npz files (e.g. val_probs*.npz) by default."""
        text = _SCRIPT_PATH.read_text(encoding="utf-8")
        self.assertIn("MAX_SMALL_NPZ_BYTES = 25 * 1024 * 1024", text)
        self.assertIn("max_small_npz = 25 * 1024 * 1024", text)

        upload_match = re.search(
            r"(LOG_EXTS = .*?\nreturn False\n|LOG_EXTS = .*?\n    return False\n)",
            text,
            re.DOTALL,
        )
        self.assertIsNotNone(upload_match)
        assert upload_match is not None

        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = pathlib.Path(tmpdir) / "run_x"
            run_dir.mkdir()
            (run_dir / "train.log").write_text("ok\n", encoding="utf-8")
            (run_dir / "eval.json").write_text("{}\n", encoding="utf-8")
            (run_dir / "val_probs_best_slot_f1.npz").write_bytes(b"npz-small")
            (run_dir / "best_slot_f1.pt").write_bytes(b"pt-best")
            (run_dir / "epoch_5.pt").write_bytes(b"pt-other")
            huge_npz = run_dir / "huge_cache.npz"
            with huge_npz.open("wb") as f:
                f.seek(26 * 1024 * 1024)
                f.write(b"\x00")

            ns_best: dict[str, object] = {"mode": "best", "pathlib": pathlib.Path}
            exec(upload_match.group(1), ns_best)
            should_upload_best = ns_best["should_upload"]
            assert callable(should_upload_best)
            uploaded_best = sorted(
                p.name for p in run_dir.iterdir() if should_upload_best(p)
            )
            self.assertEqual(
                uploaded_best,
                [
                    "best_slot_f1.pt",
                    "eval.json",
                    "train.log",
                    "val_probs_best_slot_f1.npz",
                ],
            )

            # Verify the embedded _runner.py light-tar filter selects <=25 MiB .npz too.
            tar_match = re.search(
                r"(max_small_npz = 25 \* 1024 \* 1024\n\s+files = \[.*?\])",
                text,
                re.DOTALL,
            )
            self.assertIsNotNone(tar_match)
            assert tar_match is not None
            snippet = "\n".join(
                line[8:] if line.startswith("        ") else line
                for line in tar_match.group(1)
                .replace("{{", "{")
                .replace("}}", "}")
                .splitlines()
            )
            # Rewrite relative_to("/content/runs") -> relative_to(tmp_root) for test.
            snippet = snippet.replace('"/content/runs"', repr(tmpdir))
            ns_tar: dict[str, object] = {"run_dir": run_dir}
            exec(snippet, ns_tar)
            tar_files = sorted(pathlib.Path(p).name for p in ns_tar["files"])  # type: ignore[arg-type]
            self.assertEqual(
                tar_files,
                ["eval.json", "train.log", "val_probs_best_slot_f1.npz"],
            )

    def test_bootstrap_combines_exec_and_sync_uses_parallel_rclone_flags(self) -> None:
        """Verify 1-exec bootstrap, pip skip/no-build-isolation, Range, and sync flags."""
        remote_text = _SCRIPT_PATH.read_text(encoding="utf-8")
        self.assertIn("bootstrap_and_start.py", remote_text)
        self.assertNotIn("setup_code.py", remote_text)
        self.assertNotIn("fetch_data.py", remote_text)
        self.assertNotIn("start_train.py", remote_text)
        self.assertIn(".installed_pyproject.sha256", remote_text)
        self.assertIn("--no-build-isolation", remote_text)
        self.assertIn("Range", remote_text)
        self.assertIn("ThreadPoolExecutor", remote_text)

        sync_text = (_REPO_ROOT / "scripts" / "colab_sync.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("--drive-chunk-size 64M", sync_text)
        self.assertIn("--transfers=16", sync_text)
        self.assertIn("--checkers=16", sync_text)
        self.assertIn("--fast-list", sync_text)

    def test_datasets_background_lsjson_invalid_grant_and_single_exec(self) -> None:
        """Verify background rclone lsjson preserves error hint & launches in 1 exec."""
        if shutil.which("bash") is None or shutil.which("timeout") is None:
            self.skipTest("bash/timeout unavailable")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            fake_home = tmp / "home"
            rclone_dir = fake_home / ".config" / "rclone"
            rclone_dir.mkdir(parents=True)
            (rclone_dir / "rclone.conf").write_text(
                '[gdrive]\ntype = drive\ntoken = {"access_token":"tok123"}\n',
                encoding="utf-8",
            )
            exec_count_file = tmp / "exec_count.txt"
            run_name = f"test-ls-{os.getpid()}"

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
                '  status) echo "not found"; exit 1 ;;\n'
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
            _write_executable(
                bin_dir / "rclone",
                "#!/usr/bin/env bash\n"
                'if [[ "${1:-}" == "lsjson" ]]; then\n'
                '  if [[ "${MOCK_LSJSON_FAIL:-0}" == "1" ]]; then\n'
                '    echo "invalid_grant: could not fetch token" >&2\n'
                "    exit 3\n"
                "  fi\n"
                '  echo \'[{"Name":"ds_a.tar","ID":"id_a","Size":1024,"ModTime":"2026-12-07T01:00:00Z"}]\'\n'
                "  exit 0\n"
                "fi\n"
                "exit 0\n",
            )

            env = os.environ.copy()
            env["HOME"] = str(fake_home)
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["TEST_EXEC_LOG"] = str(exec_count_file)

            try:
                env_fail = env.copy()
                env_fail["MOCK_LSJSON_FAIL"] = "1"
                bad = subprocess.run(
                    [
                        "bash",
                        str(_SCRIPT_PATH),
                        "--session",
                        "test-ls",
                        "--run-name",
                        run_name,
                        "--config",
                        _SAMPLE_CONFIG,
                        "--datasets",
                        "ds_a",
                        "--keep",
                    ],
                    cwd=_REPO_ROOT,
                    env=env_fail,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(bad.returncode, 3, msg=bad.stderr)
                self.assertIn("invalid_grant", bad.stderr)
                self.assertIn("colab_sync.sh reconnect", bad.stderr)

                ok = subprocess.run(
                    [
                        "bash",
                        str(_SCRIPT_PATH),
                        "--session",
                        "test-ls",
                        "--run-name",
                        run_name,
                        "--config",
                        _SAMPLE_CONFIG,
                        "--datasets",
                        "ds_a",
                        "--archive-models",
                        "none",
                        "--poll-interval",
                        "0",
                        "--keep",
                    ],
                    cwd=_REPO_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(ok.returncode, 9, msg=ok.stderr)
                exec_lines = exec_count_file.read_text(encoding="utf-8").splitlines()
                bootstrap_calls = [
                    ln for ln in exec_lines if "bootstrap_and_start.py" in ln
                ]
                self.assertEqual(len(bootstrap_calls), 1)
                self.assertIn('"id": "id_a"', bootstrap_calls[0])
                self.assertIn('"size": 1024', bootstrap_calls[0])
                self.assertIn('"mtime": "2026-12-07T01:00:00Z"', bootstrap_calls[0])
            finally:
                shutil.rmtree(
                    _REPO_ROOT / "experiments" / "colab" / run_name, ignore_errors=True
                )

    def test_archive_marker_invalidates_when_drive_id_size_or_mtime_changes(
        self,
    ) -> None:
        """Verify .unpacked_<name> records fid:size:mtime and detects stale Drive tars."""
        remote_text = _SCRIPT_PATH.read_text(encoding="utf-8")
        sig_match = re.search(
            r"(    def _archive_sig\(.*?\n        return .*?\n)",
            remote_text,
            re.DOTALL,
        )
        self.assertIsNotNone(sig_match)
        assert sig_match is not None
        fn_src = "\n".join(
            line[4:] if line.startswith("    ") else line
            for line in sig_match.group(1).splitlines()
        )
        ns: dict[str, object] = {}
        exec(fn_src, ns)
        archive_sig = ns["_archive_sig"]
        assert callable(archive_sig)

        with tempfile.TemporaryDirectory() as tmpdir:
            marker = pathlib.Path(tmpdir) / ".unpacked_meta"
            base = {"name": "meta", "id": "fid1", "size": 2048, "mtime": "t1"}
            sig_base = str(archive_sig(base))
            marker.write_text(sig_base + "\n", encoding="utf-8")
            self.assertEqual(marker.read_text(encoding="utf-8").strip(), sig_base)
            # Legacy "ok" marker, new ID, new size, or new mtime must mismatch.
            self.assertNotEqual("ok", sig_base)
            self.assertNotEqual(archive_sig({**base, "id": "fid2"}), sig_base)
            self.assertNotEqual(archive_sig({**base, "size": 4096}), sig_base)
            self.assertNotEqual(archive_sig({**base, "mtime": "t2"}), sig_base)

    def test_datasets_auto_appends_meta_archive_and_orders_after_base(self) -> None:
        """Auto-append <base>__meta after <base> and order __meta after base."""
        if shutil.which("bash") is None or shutil.which("timeout") is None:
            self.skipTest("bash/timeout unavailable")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            fake_home = tmp / "home"
            rclone_dir = fake_home / ".config" / "rclone"
            rclone_dir.mkdir(parents=True)
            (rclone_dir / "rclone.conf").write_text(
                '[gdrive]\ntype = drive\ntoken = {"access_token":"tok123"}\n',
                encoding="utf-8",
            )
            exec_log = tmp / "exec_log.txt"
            run_name = f"test-meta-{os.getpid()}"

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
                '  status) echo "not found"; exit 1 ;;\n'
                "  new|upload|stop) exit 0 ;;\n"
                "  download) exit 9 ;;\n"
                "  exec)\n"
                '    printf "%s\\n" "$*" >> "$TEST_EXEC_LOG"\n'
                '    if [[ "$*" == *bootstrap_and_start.py* ]]; then exit 0; fi\n'
                '    echo \'__POLL_HEADER__{"state":"done","rc":0,"offset":0,"tb":0}\'\n'
                "    exit 0\n"
                "    ;;\n"
                "  *) exit 0 ;;\n"
                "esac\n",
            )
            _write_executable(
                bin_dir / "rclone",
                "#!/usr/bin/env bash\n"
                'if [[ "${1:-}" == "lsjson" ]]; then\n'
                '  echo \'[{"Name":"final_data.tar","ID":"id_fd","Size":2048,"ModTime":"2026-12-07T01:00:00Z"},'
                '{"Name":"final_data__meta.tar","ID":"id_fdm","Size":512,"ModTime":"2026-12-08T01:00:00Z"},'
                '{"Name":"final_data_pad__muq.tar","ID":"id_muq","Size":4096,"ModTime":"2026-12-07T01:00:00Z"}]\'\n'
                "  exit 0\n"
                "fi\n"
                "exit 0\n",
            )

            env = os.environ.copy()
            env["HOME"] = str(fake_home)
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["TEST_EXEC_LOG"] = str(exec_log)

            try:
                res = subprocess.run(
                    [
                        "bash",
                        str(_SCRIPT_PATH),
                        "--session",
                        "test-meta",
                        "--run-name",
                        run_name,
                        "--config",
                        _SAMPLE_CONFIG,
                        "--datasets",
                        "final_data,final_data_pad__muq",
                        "--archive-models",
                        "none",
                        "--poll-interval",
                        "0",
                        "--keep",
                    ],
                    cwd=_REPO_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(res.returncode, 9, msg=res.stderr)
                self.assertIn(
                    "[colab-remote] Auto-appending 'final_data__meta' after 'final_data'",
                    res.stderr,
                )
                boot_line = [
                    ln
                    for ln in exec_log.read_text(encoding="utf-8").splitlines()
                    if "bootstrap_and_start.py" in ln
                ][-1]
                idx_fd = boot_line.find('"name": "final_data"')
                idx_meta = boot_line.find('"name": "final_data__meta"')
                idx_muq = boot_line.find('"name": "final_data_pad__muq"')
                self.assertNotIn(-1, (idx_fd, idx_meta, idx_muq), msg=boot_line)
                self.assertLess(idx_fd, idx_meta)
                self.assertLess(idx_meta, idx_muq)

                res_rev = subprocess.run(
                    [
                        "bash",
                        str(_SCRIPT_PATH),
                        "--session",
                        "test-meta",
                        "--run-name",
                        run_name,
                        "--config",
                        _SAMPLE_CONFIG,
                        "--datasets",
                        "final_data__meta,final_data,final_data_pad__muq",
                        "--archive-models",
                        "none",
                        "--poll-interval",
                        "0",
                        "--keep",
                    ],
                    cwd=_REPO_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(res_rev.returncode, 9, msg=res_rev.stderr)
                self.assertIn(
                    "[colab-remote] Reordering 'final_data__meta' after 'final_data'",
                    res_rev.stderr,
                )
                boot_rev = [
                    ln
                    for ln in exec_log.read_text(encoding="utf-8").splitlines()
                    if "bootstrap_and_start.py" in ln
                ][-1]
                self.assertEqual(boot_rev.count('"name": "final_data__meta"'), 1)
                self.assertLess(
                    boot_rev.find('"name": "final_data"'),
                    boot_rev.find('"name": "final_data__meta"'),
                )
            finally:
                shutil.rmtree(
                    _REPO_ROOT / "experiments" / "colab" / run_name, ignore_errors=True
                )

    def test_remote_unpack_forces_meta_reunpack_when_base_unpacks(self) -> None:
        """Force re-unpack of <base>__meta after <base> whenever <base> unpacks."""
        remote_text = _SCRIPT_PATH.read_text(encoding="utf-8")
        fn_match = re.search(
            r"(    def _archive_sig\(.*?\n    def _plan_pending_archives\(.*?\n        return .*?\n)",
            remote_text,
            re.DOTALL,
        )
        self.assertIsNotNone(fn_match, msg="_plan_pending_archives helper missing")
        assert fn_match is not None
        fn_src = "\n".join(
            line[4:] if line.startswith("    ") else line
            for line in fn_match.group(1).splitlines()
        )
        ns: dict[str, object] = {"pathlib": pathlib}
        exec(fn_src, ns)
        archive_sig = ns["_archive_sig"]
        plan_pending = ns["_plan_pending_archives"]
        assert callable(archive_sig) and callable(plan_pending)

        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = pathlib.Path(tmpdir)
            fd = {"name": "final_data", "id": "fd2", "size": 2048, "mtime": "t2"}
            meta = {"name": "final_data__meta", "id": "m1", "size": 512, "mtime": "t1"}
            muq = {
                "name": "final_data_pad__muq",
                "id": "q1",
                "size": 4096,
                "mtime": "t1",
            }
            # Simulate VM where meta and muq already match markers, but final_data updated.
            (data_dir / ".unpacked_final_data").write_text(
                "fd1:2048:t1\n", encoding="utf-8"
            )
            (data_dir / ".unpacked_final_data__meta").write_text(
                str(archive_sig(meta)) + "\n", encoding="utf-8"
            )
            (data_dir / ".unpacked_final_data_pad__muq").write_text(
                str(archive_sig(muq)) + "\n", encoding="utf-8"
            )
            pending = plan_pending([meta, fd, muq], data_dir)
            self.assertEqual(
                [item["name"] for item in pending],  # type: ignore[index]
                ["final_data", "final_data__meta"],
            )

    def test_bootstrap_stream_progress_helper(self) -> None:
        """Emit periodic [remote] progress heartbeats only once interval_s elapses."""
        remote_text = _SCRIPT_PATH.read_text(encoding="utf-8")
        fn_match = re.search(
            r"(    def _maybe_log_stream_progress\(.*?\n        return now\n)",
            remote_text,
            re.DOTALL,
        )
        self.assertIsNotNone(fn_match, msg="_maybe_log_stream_progress helper missing")
        assert fn_match is not None
        fn_src = "\n".join(
            line[4:] if line.startswith("    ") else line
            for line in fn_match.group(1).splitlines()
        )
        self.assertIn("_maybe_log_stream_progress(", remote_text)
        import contextlib
        import io
        import time as time_mod

        ns: dict[str, object] = {"time": time_mod}
        exec(fn_src, ns)
        log_fn = ns["_maybe_log_stream_progress"]
        assert callable(log_fn)

        now = time_mod.monotonic()
        buf_skip = io.StringIO()
        with contextlib.redirect_stdout(buf_skip):
            ret_skip = log_fn(
                "pad_expansion__muq",
                512 * 1024 * 1024,
                1024 * 1024 * 1024,
                now - 5.0,
                now - 5.0,
                30.0,
            )
        self.assertEqual(buf_skip.getvalue(), "")
        self.assertEqual(ret_skip, now - 5.0)

        buf_hit = io.StringIO()
        with contextlib.redirect_stdout(buf_hit):
            ret_hit = log_fn(
                "pad_expansion__muq",
                512 * 1024 * 1024,
                1024 * 1024 * 1024,
                now - 35.0,
                now - 35.0,
                30.0,
            )
        self.assertIn(
            "[remote]   ... pad_expansion__muq: 512/1024 MiB (50%", buf_hit.getvalue()
        )
        self.assertGreaterEqual(ret_hit, now - 1.0)

    def test_dynamic_bootstrap_timeout_and_retry_token_refresh(self) -> None:
        """Scale bootstrap timeout for large archives and refresh OAuth token on retry."""
        if shutil.which("bash") is None or shutil.which("timeout") is None:
            self.skipTest("bash/timeout unavailable")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            fake_home = tmp / "home"
            rclone_dir = fake_home / ".config" / "rclone"
            rclone_dir.mkdir(parents=True)
            rclone_conf = rclone_dir / "rclone.conf"
            exec_log = tmp / "exec_log.txt"
            run_name = f"test-boot-retry-{os.getpid()}"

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
                '  status) echo "not found"; exit 1 ;;\n'
                "  new|upload|stop) exit 0 ;;\n"
                "  download) exit 9 ;;\n"
                "  exec)\n"
                '    printf "%s\\n" "$*" >> "$TEST_EXEC_LOG"\n'
                '    if [[ "$*" == *bootstrap_and_start.py* ]]; then\n'
                '      count="$(grep -c bootstrap_and_start.py "$TEST_EXEC_LOG" || true)"\n'
                '      if [[ "$count" -eq 1 ]]; then\n'
                "        exit 1\n"
                "      fi\n"
                "      exit 0\n"
                "    fi\n"
                '    echo \'__POLL_HEADER__{"state":"done","rc":0,"offset":0,"tb":0}\'\n'
                "    exit 0\n"
                "    ;;\n"
                "  *) exit 0 ;;\n"
                "esac\n",
            )
            _write_executable(
                bin_dir / "rclone",
                "#!/usr/bin/env bash\n"
                'if [[ "${1:-}" == "lsjson" ]]; then\n'
                '  if [[ "${TEST_BIG_ARCHIVE:-0}" == "1" ]]; then\n'
                '    echo \'[{"Name":"big_a.tar","ID":"id_a","Size":40568616960},{"Name":"big_b.tar","ID":"id_b","Size":40568576000}]\'\n'
                "  else\n"
                '    echo \'[{"Name":"tiny.tar","ID":"id_t","Size":1048576}]\'\n'
                "  fi\n"
                "  exit 0\n"
                'elif [[ "${1:-}" == "lsd" ]]; then\n'
                '  printf "[gdrive]\\ntype = drive\\ntoken = {\\"access_token\\":\\"tok_refreshed\\"}\\n" > "$TEST_RCLONE_CONF"\n'
                "  exit 0\n"
                "fi\n"
                "exit 0\n",
            )

            env = os.environ.copy()
            env["HOME"] = str(fake_home)
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["TEST_EXEC_LOG"] = str(exec_log)
            env["TEST_RCLONE_CONF"] = str(rclone_conf)
            env["COLAB_RETRY_SLEEP_SEC"] = "0"

            try:
                rclone_conf.write_text(
                    '[gdrive]\ntype = drive\ntoken = {"access_token":"tok_old"}\n',
                    encoding="utf-8",
                )
                env["TEST_BIG_ARCHIVE"] = "1"
                res_big = subprocess.run(
                    [
                        "bash",
                        str(_SCRIPT_PATH),
                        "--session",
                        "test-big",
                        "--run-name",
                        run_name,
                        "--config",
                        _SAMPLE_CONFIG,
                        "--datasets",
                        "big_a,big_b",
                        "--archive-models",
                        "none",
                        "--poll-interval",
                        "0",
                        "--keep",
                    ],
                    cwd=_REPO_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(res_big.returncode, 9, msg=res_big.stderr)
                expected_big = int(81137192960 / (15 * 1024 * 1024)) + 600
                self.assertIn(f"(timeout={expected_big}s)", res_big.stdout)
                self.assertIn(
                    "Retrying bootstrap (2/3) with refreshed Drive OAuth token",
                    res_big.stderr,
                )
                boot_lines = [
                    ln
                    for ln in exec_log.read_text(encoding="utf-8").splitlines()
                    if "bootstrap_and_start.py" in ln
                ]
                self.assertEqual(len(boot_lines), 2)
                self.assertIn("GDRIVE_ACCESS_TOKEN=tok_old", boot_lines[0])
                self.assertIn("GDRIVE_ACCESS_TOKEN=tok_refreshed", boot_lines[1])

                exec_log.unlink()
                rclone_conf.write_text(
                    '[gdrive]\ntype = drive\ntoken = {"access_token":"tok_old"}\n',
                    encoding="utf-8",
                )
                env["TEST_BIG_ARCHIVE"] = "0"
                res_tiny = subprocess.run(
                    [
                        "bash",
                        str(_SCRIPT_PATH),
                        "--session",
                        "test-tiny",
                        "--run-name",
                        run_name,
                        "--config",
                        _SAMPLE_CONFIG,
                        "--datasets",
                        "tiny",
                        "--archive-models",
                        "none",
                        "--poll-interval",
                        "0",
                        "--keep",
                    ],
                    cwd=_REPO_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(res_tiny.returncode, 9, msg=res_tiny.stderr)
                self.assertIn("(timeout=780s)", res_tiny.stdout)
            finally:
                shutil.rmtree(
                    _REPO_ROOT / "experiments" / "colab" / run_name, ignore_errors=True
                )

    @unittest.skipIf(
        sys.platform == "win32" or shutil.which("bash") is None,
        "POSIX bash required",
    )
    def test_auto_compile_flag_for_colab_gpu_training(self) -> None:
        """Auto-enable --compile on GPU training scripts unless --no-compile or TPU."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            fake_home = tmp / "home"
            fake_home.mkdir()
            exec_log = tmp / "exec_log.txt"
            run_name = f"test-auto-compile-{os.getpid()}"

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
                '  status) echo "not found"; exit 1 ;;\n'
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
            env["HOME"] = str(fake_home)
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["TEST_EXEC_LOG"] = str(exec_log)

            def _run_case(
                extra_cli: list[str],
            ) -> tuple[subprocess.CompletedProcess[str], str]:
                exec_log.unlink(missing_ok=True)
                res = subprocess.run(
                    [
                        "bash",
                        str(_SCRIPT_PATH),
                        "--session",
                        "test-comp",
                        "--run-name",
                        run_name,
                        "--config",
                        _SAMPLE_CONFIG,
                        "--allow-no-datasets",
                        "--archive-models",
                        "none",
                        "--poll-interval",
                        "0",
                        "--keep",
                        *extra_cli,
                    ],
                    cwd=_REPO_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(res.returncode, 9, msg=res.stderr)
                boot = [
                    ln
                    for ln in exec_log.read_text(encoding="utf-8").splitlines()
                    if "bootstrap_and_start.py" in ln
                ]
                self.assertEqual(len(boot), 1)
                return res, boot[0]

            try:
                res_s1, boot_s1 = _run_case(
                    ["--gpu", "L4", "--script", "scripts/train_itgpt_placement.py"]
                )
                self.assertIn("Auto-enabling --compile on Colab GPU", res_s1.stdout)
                self.assertIn("STEPCOVNET_EXTRA_ARGS=--compile", boot_s1)

                res_s2, boot_s2 = _run_case(
                    [
                        "--gpu",
                        "L4",
                        "--script",
                        "scripts/train_selection.py",
                        "--extra-args",
                        "--epochs=5",
                    ]
                )
                self.assertIn("Auto-enabling --compile on Colab GPU", res_s2.stdout)
                self.assertIn("STEPCOVNET_EXTRA_ARGS=--epochs=5 --compile", boot_s2)

                res_optout, boot_optout = _run_case(
                    [
                        "--gpu",
                        "L4",
                        "--script",
                        "scripts/train_itgpt_placement.py",
                        "--no-compile",
                    ]
                )
                self.assertNotIn("Auto-enabling --compile", res_optout.stdout)
                self.assertIn("STEPCOVNET_EXTRA_ARGS= ", boot_optout + " ")

                res_tpu, boot_tpu = _run_case(
                    [
                        "--tpu",
                        "V5E1",
                        "--script",
                        "scripts/train_selection.py",
                        "--extra-args",
                        "--device tpu",
                    ]
                )
                self.assertNotIn("Auto-enabling --compile", res_tpu.stdout)
                self.assertNotIn("--compile", boot_tpu)

                res_eval, boot_eval = _run_case(
                    ["--gpu", "L4", "--script", "scripts/eval_itgpt_placement.py"]
                )
                self.assertNotIn("Auto-enabling --compile", res_eval.stdout)
                self.assertNotIn("--compile", boot_eval)
            finally:
                shutil.rmtree(
                    _REPO_ROOT / "experiments" / "colab" / run_name, ignore_errors=True
                )

    def test_colab_exec_retry_suppresses_transient_connection_lost_traceback(
        self,
    ) -> None:
        """Suppress scary Connection-was-lost tracebacks on safe retries, keep terminal stderr."""
        script_text = _SCRIPT_PATH.read_text(encoding="utf-8")
        m = re.search(
            r"(colab_exec_retry\(\) \{.*?\n\})\n",
            script_text,
            re.DOTALL,
        )
        self.assertIsNotNone(m)
        assert m is not None
        fn_src = m.group(1)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            counter = tmp / "attempt.txt"
            fake_colab = tmp / "fake_colab"
            fake_colab.write_text(
                "#!/usr/bin/env python3\n"
                "import pathlib, sys, time\n"
                f"p = pathlib.Path({str(counter)!r})\n"
                "n = int(p.read_text()) + 1 if p.exists() else 1\n"
                "p.write_text(str(n))\n"
                "if n == 1:\n"
                "    sys.stderr.write('Traceback\\nRuntimeError: Connection was lost.\\n')\n"
                "    sys.stderr.flush()\n"
                "    time.sleep(30)\n"
                "print('[remote] recovered ok')\n",
                encoding="utf-8",
            )
            fake_colab.chmod(0o755)
            wrapper = (
                f"set -euo pipefail\n"
                f"COLAB={str(fake_colab)!r}\n"
                f"COLAB_GLOBAL=()\n"
                f"COLAB_RETRY_SLEEP_SEC=0\n"
                f"SESSION=s1\n"
                f"{fn_src}\n"
                f"colab_exec_retry 2 20 -f dummy.py\n"
            )
            res = subprocess.run(
                ["bash", "-c", wrapper],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertIn("[remote] recovered ok", res.stdout)
            self.assertIn("WebSocket disconnected", res.stdout)
            self.assertNotIn("Traceback", res.stdout)
            self.assertNotIn("Traceback", res.stderr)
            self.assertNotIn("RuntimeError: Connection was lost.", res.stderr)

            # Terminal failure (max_attempts=1) must still surface full stderr.
            counter.unlink()
            wrapper_fail = (
                f"set -euo pipefail\n"
                f"COLAB={str(fake_colab)!r}\n"
                f"COLAB_GLOBAL=()\n"
                f"COLAB_RETRY_SLEEP_SEC=0\n"
                f"SESSION=s1\n"
                f"{fn_src}\n"
                f"colab_exec_retry 1 20 -f dummy.py\n"
            )
            res_fail = subprocess.run(
                ["bash", "-c", wrapper_fail],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            self.assertEqual(res_fail.returncode, 125)
            self.assertIn("RuntimeError: Connection was lost.", res_fail.stderr)

            # Rich traceback emitted on stdout must also be suppressed on transient retry.
            counter.unlink()
            fake_colab.write_text(
                "#!/usr/bin/env python3\n"
                "import pathlib, sys, time\n"
                f"p = pathlib.Path({str(counter)!r})\n"
                "n = int(p.read_text()) + 1 if p.exists() else 1\n"
                "p.write_text(str(n))\n"
                "if n == 1:\n"
                "    sys.stdout.write('╭─ Traceback (most recent call last) ─╮\\n')\n"
                "    sys.stdout.write('RuntimeError: Connection was lost.\\n')\n"
                "    sys.stdout.flush()\n"
                "    time.sleep(30)\n"
                "print('[remote] recovered stdout ok')\n",
                encoding="utf-8",
            )
            fake_colab.chmod(0o755)
            res_out = subprocess.run(
                ["bash", "-c", wrapper],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            self.assertEqual(res_out.returncode, 0, msg=res_out.stderr)
            self.assertIn("[remote] recovered stdout ok", res_out.stdout)
            self.assertNotIn("Traceback", res_out.stdout)
            self.assertNotIn("RuntimeError: Connection was lost.", res_out.stdout)

    def test_read_rclone_access_token_proactively_refreshes_expiring_token(
        self,
    ) -> None:
        """Proactively refresh tokens expiring within 30 min using a temp rclone.conf."""
        if shutil.which("bash") is None:
            self.skipTest("bash unavailable")
        import datetime  # noqa: PLC0415

        script_text = _SCRIPT_PATH.read_text(encoding="utf-8")
        m = re.search(
            r"read_rclone_access_token\(\) \{.*?\n\}", script_text, flags=re.DOTALL
        )
        self.assertIsNotNone(m)
        assert m is not None
        fn_src = m.group(0)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            fake_home = tmp / "home"
            rclone_dir = fake_home / ".config" / "rclone"
            rclone_dir.mkdir(parents=True)
            rclone_conf = rclone_dir / "rclone.conf"
            rclone_log = tmp / "rclone.log"
            fake_rclone = tmp / "fake_rclone"
            _write_executable(
                fake_rclone,
                "#!/usr/bin/env bash\n"
                'printf "%s\\n" "$*" >> "$TEST_RCLONE_LOG"\n'
                'if [[ "${1:-}" == "--config" ]]; then\n'
                '  cfg="$2"\n'
                '  printf "[gdrive]\\ntype = drive\\ntoken = {\\"access_token\\":\\"tok_refreshed\\",\\"expiry\\":\\"2099-01-01T00:00:00Z\\"}\\n" > "$cfg"\n'
                "fi\n"
                "exit 0\n",
            )

            now = datetime.datetime.now(datetime.UTC)
            fresh_exp = (now + datetime.timedelta(minutes=50)).isoformat()
            soon_exp = (now + datetime.timedelta(minutes=5)).isoformat()

            env = os.environ.copy()
            env["HOME"] = str(fake_home)
            env["TEST_RCLONE_LOG"] = str(rclone_log)

            # Case 1: >= 30 min TTL -> returns existing token without calling rclone.
            rclone_conf.write_text(
                f'[gdrive]\ntype = drive\ntoken = {{"access_token":"tok_fresh","expiry":"{fresh_exp}"}}\n',
                encoding="utf-8",
            )
            wrapper = (
                f"set -euo pipefail\n"
                f"REMOTE=gdrive\n"
                f"RCLONE={str(fake_rclone)!r}\n"
                f"TMPD={str(tmp)!r}\n"
                f"{fn_src}\n"
                f"read_rclone_access_token\n"
            )
            res_fresh = subprocess.run(
                ["bash", "-c", wrapper],
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )
            self.assertEqual(res_fresh.returncode, 0, msg=res_fresh.stderr)
            self.assertEqual(res_fresh.stdout, "tok_fresh")
            self.assertFalse(rclone_log.exists())

            # Case 2: < 30 min TTL -> refreshes via temp config without mutating user rclone.conf.
            orig_text = f'[gdrive]\ntype = drive\ntoken = {{"access_token":"tok_expiring","expiry":"{soon_exp}"}}\n'
            rclone_conf.write_text(orig_text, encoding="utf-8")
            res_soon = subprocess.run(
                ["bash", "-c", wrapper],
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )
            self.assertEqual(res_soon.returncode, 0, msg=res_soon.stderr)
            self.assertEqual(res_soon.stdout, "tok_refreshed")
            self.assertIn("--config", rclone_log.read_text(encoding="utf-8"))
            self.assertEqual(rclone_conf.read_text(encoding="utf-8"), orig_text)

            # Case 3: Go RFC3339Nano 8-digit fractional seconds expiring soon -> refreshes cleanly.
            nano_exp = (now + datetime.timedelta(minutes=2)).strftime(
                "%Y-%m-%dT%H:%M:%S"
            ) + ".14685147+00:00"
            rclone_log.unlink(missing_ok=True)
            rclone_conf.write_text(
                f'[gdrive]\ntype = drive\ntoken = {{"access_token":"tok_nano","expiry":"{nano_exp}"}}\n',
                encoding="utf-8",
            )
            res_nano = subprocess.run(
                ["bash", "-c", wrapper],
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )
            self.assertEqual(res_nano.returncode, 0, msg=res_nano.stderr)
            self.assertEqual(res_nano.stdout, "tok_refreshed")
            self.assertIn("--config", rclone_log.read_text(encoding="utf-8"))

    @unittest.skipIf(
        sys.platform == "win32"
        or shutil.which("bash") is None
        or shutil.which("timeout") is None,
        "POSIX bash and timeout required",
    )
    def test_fresh_session_rejects_missing_datasets_before_provisioning(self) -> None:
        """Fail fast before `colab new` when a fresh session omits --datasets for a data/ config."""
        text = _SCRIPT_PATH.read_text(encoding="utf-8")
        self.assertIn(
            'env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")',
            text,
        )
        self.assertIn(
            'env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")', text
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            new_called = tmp / "new_called.txt"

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
                'case "$cmd" in\n'
                '  status) echo "not found"; exit 1 ;;\n'
                '  new) echo "CALLED" > "$TEST_NEW_CALLED"; exit 0 ;;\n'
                "  *) exit 0 ;;\n"
                "esac\n",
            )
            _write_executable(bin_dir / "rclone", "#!/usr/bin/env bash\nexit 0\n")

            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            env["TEST_NEW_CALLED"] = str(new_called)

            proc = subprocess.run(
                [
                    "bash",
                    str(_SCRIPT_PATH),
                    "--session",
                    "test-fresh-nods",
                    "--gpu",
                    "L4",
                    "--run-name",
                    "test-r",
                    "--config",
                    _SAMPLE_CONFIG,
                ],
                cwd=_REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2, msg=proc.stderr)
            self.assertIn(
                "--datasets is required on a fresh Colab session", proc.stderr
            )
            self.assertFalse(new_called.exists())

    @unittest.skipIf(
        sys.platform == "win32"
        or shutil.which("bash") is None
        or shutil.which("timeout") is None,
        "POSIX bash and timeout required",
    )
    def test_gpu_412_prints_separate_tpu_v5e1_pool_hint(self) -> None:
        """Emit actionable variant=TPU V5E1 hint on GPU HTTP 412 via log or stderr only."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            log_file = tmp / "colab.log"
            # Seed a stale pre-existing 412 line before log_start_line.
            log_file.write_text(
                "2026-12-21 colab_cli - WARNING - Response: 412 Precondition Failed\n",
                encoding="utf-8",
            )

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
                'case "$cmd" in\n'
                '  status) echo "not found"; exit 1 ;;\n'
                "  stop) exit 0 ;;\n"
                "  new)\n"
                '    case "${TEST_412_MODE:-stderr}" in\n'
                "      log_large)\n"
                '        echo "2026-12-22 colab_cli - WARNING - HTTP/1.1 412" >> "$COLAB_LOG_FILE"\n'
                # >64 KiB padding after match guards against pipefail SIGPIPE on grep -q.
                '        python3 -c "print(\'pad \' * 20000)" >> "$COLAB_LOG_FILE"\n'
                "        exit 1\n"
                "        ;;\n"
                "      stderr_only)\n"
                '        echo "Allocation refused: too many active sessions" >&2\n'
                "        exit 1\n"
                "        ;;\n"
                "      non_412)\n"
                '        echo "2026-12-22 colab_cli - WARNING - HTTP/1.1 503 Service Unavailable" >> "$COLAB_LOG_FILE"\n'
                '        echo "Backend busy" >&2\n'
                "        exit 1\n"
                "        ;;\n"
                "    esac\n"
                "    ;;\n"
                "  *) exit 0 ;;\n"
                "esac\n",
            )
            _write_executable(bin_dir / "rclone", "#!/usr/bin/env bash\nexit 0\n")

            def _run_case(
                mode: str, *extra_args: str
            ) -> subprocess.CompletedProcess[str]:
                env = os.environ.copy()
                env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
                env["COLAB_LOG_FILE"] = str(log_file)
                env["TEST_412_MODE"] = mode
                return subprocess.run(
                    [
                        "bash",
                        str(_SCRIPT_PATH),
                        "--session",
                        f"test-{mode}",
                        *extra_args,
                        "--run-name",
                        "test-r",
                        "--config",
                        _SAMPLE_CONFIG,
                        "--allow-no-datasets",
                    ],
                    cwd=_REPO_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )

            # 1. Non-412 GPU failure must ignore stale pre-existing 412 in log.
            proc_503 = _run_case("non_412", "--gpu", "L4")
            self.assertEqual(proc_503.returncode, 1, msg=proc_503.stderr)
            self.assertNotIn("variant=GPU", proc_503.stderr)
            self.assertNotIn("variant=TPU pool", proc_503.stderr)

            # 2. Log-only bare HTTP/1.1 412 with >64 KiB trailing log (no SIGPIPE suppression).
            proc_log = _run_case("log_large", "--gpu", "A100", "--standard-mem")
            self.assertEqual(proc_log.returncode, 1, msg=proc_log.stderr)
            self.assertIn("variant=GPU", proc_log.stderr)
            self.assertIn("sessions", proc_log.stderr)
            self.assertIn("variant=TPU pool", proc_log.stderr)
            self.assertIn("--tpu V5E1", proc_log.stderr)
            self.assertIn("--state-config", proc_log.stderr)

            # 3. Stderr-only 412 message with clean log slice.
            proc_stderr = _run_case("stderr_only", "--gpu", "T4")
            self.assertEqual(proc_stderr.returncode, 1, msg=proc_stderr.stderr)
            self.assertIn("variant=TPU pool", proc_stderr.stderr)
            self.assertIn("--tpu V5E1", proc_stderr.stderr)

            # 4. TPU 412 must not emit either GPU->TPU hint line.
            proc_tpu = _run_case("stderr_only", "--tpu", "V5E1")
            self.assertEqual(proc_tpu.returncode, 1, msg=proc_tpu.stderr)
            self.assertNotIn("variant=GPU", proc_tpu.stderr)
            self.assertNotIn("variant=TPU pool", proc_tpu.stderr)

    def test_all_drive_urlopen_calls_have_explicit_timeout(self) -> None:
        """AST-verify every embedded urlopen() sets timeout= and short-read guards exist."""
        import ast
        import re

        text = _SCRIPT_PATH.read_text(encoding="utf-8")
        blocks = re.findall(r"<<'PYEOF'[^\n]*\n(.*?)\nPYEOF", text, flags=re.DOTALL)
        self.assertEqual(len(blocks), len(re.findall(r"<<'PYEOF'", text)))
        self.assertGreaterEqual(len(blocks), 13)
        urlopen_calls = 0
        for idx, block in enumerate(blocks):
            tree = ast.parse(block, filename=f"colab_run_remote.sh:PYEOF#{idx}")
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                is_urlopen = (isinstance(func, ast.Name) and func.id == "urlopen") or (
                    isinstance(func, ast.Attribute) and func.attr == "urlopen"
                )
                if not is_urlopen:
                    continue
                urlopen_calls += 1
                timeout_kw = next(
                    (kw for kw in node.keywords if kw.arg == "timeout"), None
                )
                self.assertIsNotNone(
                    timeout_kw,
                    msg=f"Missing timeout= in PYEOF#{idx} line {node.lineno}",
                )
                assert timeout_kw is not None
                self.assertFalse(
                    isinstance(timeout_kw.value, ast.Constant)
                    and timeout_kw.value.value is None,
                    msg=f"timeout=None in PYEOF#{idx} line {node.lineno}",
                )
        self.assertGreaterEqual(urlopen_calls, 7)
        self.assertIn("Short Range read for", text)
        self.assertIn("Short stream read for", text)
        self.assertIn("Short read for", text)

    @unittest.skipIf(
        sys.platform == "win32"
        or shutil.which("bash") is None
        or shutil.which("timeout") is None,
        "POSIX bash and timeout required",
    )
    def test_attach_fails_fast_when_session_missing_in_default_state_config(
        self,
    ) -> None:
        """Fail fast with --state-config hint without invoking colab stop."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            calls_log = tmp / "colab_calls.txt"
            _write_executable(
                bin_dir / "colab",
                "#!/usr/bin/env bash\n"
                "while [[ $# -gt 0 ]]; do\n"
                '  case "$1" in\n'
                "    --auth|--config) shift 2 ;;\n"
                "    *) break ;;\n"
                "  esac\n"
                "done\n"
                'echo "$*" >> "$TEST_COLAB_CALLS"\n'
                'case "${1:-}" in\n'
                '  status) echo "${TEST_STATUS_MSG:-Session not found}"; exit 1 ;;\n'
                "  *) exit 0 ;;\n"
                "esac\n",
            )
            _write_executable(bin_dir / "rclone", "#!/usr/bin/env bash\nexit 0\n")
            for status_msg in ("Session not found", "No active sessions."):
                calls_log.write_text("", encoding="utf-8")
                env = os.environ.copy()
                env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
                env["TEST_COLAB_CALLS"] = str(calls_log)
                env["TEST_STATUS_MSG"] = status_msg
                proc = subprocess.run(
                    [
                        "bash",
                        str(_SCRIPT_PATH),
                        "--session",
                        "test-missing-attach",
                        "--run-name",
                        "test-run",
                        "--attach",
                    ],
                    cwd=_REPO_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 2, msg=proc.stderr)
                self.assertIn("--state-config", proc.stderr)
                self.assertNotIn("Stopping session", proc.stdout)
                calls = calls_log.read_text(encoding="utf-8").splitlines()
                self.assertEqual(calls, ["status -s test-missing-attach"])

    @unittest.skipIf(
        sys.platform == "win32" or shutil.which("bash") is None,
        "POSIX bash required",
    )
    def test_preflight_rejects_missing_drum_and_chroma_sidecar_archives(self) -> None:
        """Fail fast at 0 CU without calling colab/rclone, and verify remote preflight."""
        import json as _json

        import numpy as _np

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            calls_log = tmp / "calls.log"
            calls_log.write_text("", encoding="utf-8")
            _write_executable(
                bin_dir / "colab",
                '#!/usr/bin/env bash\necho "colab $*" >> "$TEST_CALLS_LOG"\nexit 0\n',
            )
            _write_executable(
                bin_dir / "rclone",
                '#!/usr/bin/env bash\necho "rclone $*" >> "$TEST_CALLS_LOG"\nexit 0\n',
            )
            cfg_path = _REPO_ROOT / "configs" / "_tmp_test_sidecar_preflight.json"
            try:
                cfg_path.write_text(
                    '{"dataset": {"use_drum_local_sim_input": true, "use_chroma_contour_sim_input": true}}',
                    encoding="utf-8",
                )
                env = os.environ.copy()
                env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
                env["TEST_CALLS_LOG"] = str(calls_log)
                env.pop("STEPCOVNET_ALLOW_MISSING_DRUM_STEMS", None)
                env.pop("STEPCOVNET_ALLOW_MISSING_CHROMA", None)
                for bad_ds, expected_hint in (
                    ("final_data__meta", "__stems48_44k"),
                    ("final_data__stems48_44k", "__chroma"),
                ):
                    calls_log.write_text("", encoding="utf-8")
                    proc = subprocess.run(
                        [
                            "bash",
                            str(_SCRIPT_PATH),
                            "--session",
                            "test-preflight-sidecar",
                            "--run-name",
                            "test-run",
                            "--config",
                            "configs/_tmp_test_sidecar_preflight.json",
                            "--datasets",
                            bad_ds,
                        ],
                        cwd=_REPO_ROOT,
                        env=env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(proc.returncode, 2, msg=proc.stderr)
                    self.assertIn(expected_hint, proc.stderr)
                    self.assertNotIn("Stopping session", proc.stdout)
                    # Local preflight runs BEFORE trap cleanup / LSJSON / colab calls.
                    self.assertEqual(calls_log.read_text(encoding="utf-8"), "")
            finally:
                cfg_path.unlink(missing_ok=True)

            # Verify monolithic & selection_aux_cache archives pass local preflight
            # and remote env forwarding + non-retryable rc=2 handling are present.
            script_text = _SCRIPT_PATH.read_text(encoding="utf-8")
            self.assertEqual(
                script_text.count(
                    '--env "STEPCOVNET_ALLOW_MISSING_DRUM_STEMS=${STEPCOVNET_ALLOW_MISSING_DRUM_STEMS:-}"'
                ),
                2,
            )
            self.assertEqual(
                script_text.count(
                    '--env "STEPCOVNET_ALLOW_MISSING_CHROMA=${STEPCOVNET_ALLOW_MISSING_CHROMA:-}"'
                ),
                2,
            )
            self.assertIn("non-retryable preflight failure (rc=2)", script_text)
            self.assertIn("non-retryable remote preflight failure (rc=2)", script_text)
            # Extract and execute the real remote preflight Python block.
            marker_start = "# Remote 0-step sidecar preflight"
            marker_end = "\nmeta = {"
            i0 = script_text.index(marker_start)
            i1 = script_text.index(marker_end, i0)
            remote_block = script_text[i0:i1]
            work = tmp / "work"
            (work / "data").mkdir(parents=True)
            rcfg_path = work / "cfg.json"
            rcfg_path.write_text(
                _json.dumps(
                    {
                        "dataset": {
                            "use_drum_local_sim_input": True,
                            "use_chroma_contour_sim_input": True,
                        }
                    }
                ),
                encoding="utf-8",
            )
            ns_base = {
                "work": work,
                "config_path": "cfg.json",
                "os": os,
                "sys": sys,
                "json": _json,
            }
            # 1) Empty work/data fails with SystemExit(2).
            with self.assertRaises(SystemExit) as cm:
                exec(compile(remote_block, "<remote_preflight>", "exec"), dict(ns_base))
            self.assertEqual(cm.exception.code, 2)
            # 2) Poisoned all-zero .core.npz still fails with SystemExit(2).
            cache_v1 = work / "data" / "selection_aux_cache" / "v1"
            cache_v1.mkdir(parents=True)
            _np.savez(
                cache_v1 / "poison.core.npz",
                drum_local_sim=_np.zeros((4, 6), dtype=_np.float32),
                chroma_contour_sim=_np.zeros((4, 6), dtype=_np.float32),
            )
            with self.assertRaises(SystemExit) as cm2:
                exec(compile(remote_block, "<remote_preflight>", "exec"), dict(ns_base))
            self.assertEqual(cm2.exception.code, 2)
            # 3) Non-zero .core.npz passes for both drum and chroma.
            nz = _np.zeros((4, 6), dtype=_np.float32)
            nz[0, 0] = 1.0
            _np.savez(
                cache_v1 / "good.core.npz",
                drum_local_sim=nz,
                chroma_contour_sim=nz,
            )
            exec(compile(remote_block, "<remote_preflight>", "exec"), dict(ns_base))
            # 4) Raw stems48_44k.npy + raw .ogg audio pass without cache.
            (cache_v1 / "good.core.npz").unlink()
            (cache_v1 / "poison.core.npz").unlink()
            (work / "data" / "a.stems48_44k.npy").write_bytes(b"x")
            (work / "data" / "a.ogg").write_bytes(b"x")
            exec(compile(remote_block, "<remote_preflight>", "exec"), dict(ns_base))

    def test_decimate_ssl_fail_fast_and_reuse_session_mismatch_guard(self) -> None:
        """Reject invalid/mixed-rate --decimate-ssl configs and mismatched disk markers."""
        if shutil.which("bash") is None:
            self.skipTest("bash unavailable")
        trissl_rel = (
            "configs/stage1/"
            "s1_axial2d_trissl_192d6l_44k_abp015_oct25_mcd25_sc_multigenre_l4.json"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            # 1) Invalid COLAB_DECIMATE_SSL env var fails fast (exit 2).
            env_bad = {**os.environ, "COLAB_DECIMATE_SSL": "0"}
            res_env = subprocess.run(
                [
                    "bash",
                    str(_SCRIPT_PATH),
                    "--session",
                    "s",
                    "--run-name",
                    "r",
                    "--script",
                    "scripts/train_itgpt_placement.py",
                    "--config",
                    _SAMPLE_CONFIG,
                ],
                cwd=_REPO_ROOT,
                env=env_bad,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_env.returncode, 2, msg=res_env.stderr)
            self.assertIn("positive integer", res_env.stderr)

            # 2) Stage-2A train_kind_planner.py rejected with --decimate-ssl 2.
            res_s2a = subprocess.run(
                [
                    "bash",
                    str(_SCRIPT_PATH),
                    "--session",
                    "s",
                    "--run-name",
                    "r",
                    "--script",
                    "scripts/train_kind_planner.py",
                    "--config",
                    _SAMPLE_CONFIG,
                    "--decimate-ssl",
                    "2",
                ],
                cwd=_REPO_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_s2a.returncode, 2, msg=res_s2a.stderr)
            self.assertIn("Stage-1 placement scripts", res_s2a.stderr)

            # 3) Tri-SSL config referencing .mert* rejected with --decimate-ssl 2.
            res_tri = subprocess.run(
                [
                    "bash",
                    str(_SCRIPT_PATH),
                    "--session",
                    "s",
                    "--run-name",
                    "r",
                    "--script",
                    "scripts/train_itgpt_placement.py",
                    "--config",
                    trissl_rel,
                    "--decimate-ssl",
                    "2",
                ],
                cwd=_REPO_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_tri.returncode, 2, msg=res_tri.stderr)
            self.assertIn(".mert*", res_tri.stderr)

            # 4) --datasets mentioning __mert (including uppercase), monolithic, or non-canonical SSL rejected.
            for bad_ds, expected in (
                ("final_data__meta,final_data__MERT_l2_6_10_16", "__mert"),
                ("final_data,final_data_pad__muq", "monolithic"),
                ("final_data__meta,final_data__muq_fp16", "canonical"),
            ):
                res_ds = subprocess.run(
                    [
                        "bash",
                        str(_SCRIPT_PATH),
                        "--session",
                        "s",
                        "--run-name",
                        "r",
                        "--script",
                        "scripts/train_itgpt_placement.py",
                        "--config",
                        _SAMPLE_CONFIG,
                        "--datasets",
                        bad_ds,
                        "--decimate-ssl",
                        "2",
                    ],
                    cwd=_REPO_ROOT,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res_ds.returncode, 2, msg=res_ds.stderr)
                self.assertIn(expected, res_ds.stderr)

            # 4b) Unsupported --eval-cmd rejected with --decimate-ssl 2.
            res_eval = subprocess.run(
                [
                    "bash",
                    str(_SCRIPT_PATH),
                    "--session",
                    "s",
                    "--run-name",
                    "r",
                    "--script",
                    "scripts/train_itgpt_placement.py",
                    "--config",
                    _SAMPLE_CONFIG,
                    "--eval-cmd",
                    "python scripts/eval_selection.py --config={CONFIG}",
                    "--decimate-ssl",
                    "2",
                ],
                cwd=_REPO_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_eval.returncode, 2, msg=res_eval.stderr)
            self.assertIn("eval_itgpt_placement.py", res_eval.stderr)

            # 4c) Malformed JSON, dataset=null, or omitted mert_cache_suffix cannot bypass guard.
            tmp_cfg_rel = f"configs/_tmp_dec_guard_{os.getpid()}.json"
            tmp_cfg_path = _REPO_ROOT / tmp_cfg_rel
            try:
                for payload, expected in (
                    ("{not-json", "failed to parse"),
                    ('{"dataset": null}', "dict 'dataset'"),
                    ('{"dataset": {}}', "mert_cache_suffix"),
                    (
                        '{"dataset": {"mert_cache_suffix": ".custom.npy"}}',
                        "only supports",
                    ),
                ):
                    tmp_cfg_path.write_text(payload, encoding="utf-8")
                    res_cfg = subprocess.run(
                        [
                            "bash",
                            str(_SCRIPT_PATH),
                            "--session",
                            "s",
                            "--run-name",
                            "r",
                            "--script",
                            "scripts/train_itgpt_placement.py",
                            "--config",
                            tmp_cfg_rel,
                            "--decimate-ssl",
                            "2",
                        ],
                        cwd=_REPO_ROOT,
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(res_cfg.returncode, 2, msg=res_cfg.stderr)
                    self.assertIn(expected, res_cfg.stderr)
            finally:
                tmp_cfg_path.unlink(missing_ok=True)

            # 5) Remote --reuse-session guard catches .inprogress, dec2 vs 1, and dec1 vs 2.
            script_text = _SCRIPT_PATH.read_text(encoding="utf-8")
            m0 = "# Guard --reuse-session against interrupted unpacks"
            m1 = "\n# Remote 0-step sidecar preflight"
            guard_block = script_text[script_text.index(m0) : script_text.index(m1)]
            work = tmp / "work"
            (work / "data").mkdir(parents=True)
            inprog = work / "data" / ".unpacked_multigenre_v2__muq.inprogress"
            inprog.write_text("fid1:100:t1:dec2\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as cm_inprog:
                exec(
                    compile(guard_block, "<reuse_inprog_guard>", "exec"),
                    {"work": work, "decimate_ssl": 2, "sys": sys},
                )
            self.assertEqual(cm_inprog.exception.code, 2)
            inprog.unlink()

            mrk = work / "data" / ".unpacked_multigenre_v2__muq"
            mrk.write_text("fid1:100:t1:dec2\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as cm_mis:
                exec(
                    compile(guard_block, "<reuse_stride_guard>", "exec"),
                    {"work": work, "decimate_ssl": 1, "sys": sys},
                )
            self.assertEqual(cm_mis.exception.code, 2)
            # Disk dec=1 vs requested dec=2 also fails.
            mrk.write_text("fid1:100:t1\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as cm_rev:
                exec(
                    compile(guard_block, "<reuse_stride_rev_guard>", "exec"),
                    {"work": work, "decimate_ssl": 2, "sys": sys},
                )
            self.assertEqual(cm_rev.exception.code, 2)
            # On-disk monolithic archive or non-canonical SSL archive rejected on --reuse-session --decimate-ssl 2.
            mono_mrk = work / "data" / ".unpacked_literature_fraxtil_orig"
            mono_mrk.write_text("fid_mono:100:t1\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as cm_mono:
                exec(
                    compile(guard_block, "<reuse_mono_guard>", "exec"),
                    {"work": work, "decimate_ssl": 2, "sys": sys},
                )
            self.assertEqual(cm_mono.exception.code, 2)
            mono_mrk.unlink()

            noncanon_mrk = work / "data" / ".unpacked_foo__muq_fp16"
            noncanon_mrk.write_text("fid_nc:100:t1\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as cm_nc:
                exec(
                    compile(guard_block, "<reuse_noncanon_guard>", "exec"),
                    {"work": work, "decimate_ssl": 2, "sys": sys},
                )
            self.assertEqual(cm_nc.exception.code, 2)
            noncanon_mrk.unlink()

            # Matching decimate_ssl=2 passes cleanly.
            mrk.write_text("fid1:100:t1:dec2\n", encoding="utf-8")
            exec(
                compile(guard_block, "<reuse_stride_guard>", "exec"),
                {"work": work, "decimate_ssl": 2, "sys": sys},
            )

            # 6) Execute the real embedded _decimate_tar_script on a real tar stream.
            import io as _io
            import tarfile as _tarfile

            import numpy as _np

            s0 = script_text.index("    _decimate_tar_script = (")
            s1 = script_text.index("\n    def _should_decimate(", s0)
            dec_src = "\n".join(
                ln[4:] if ln.startswith("    ") else ln
                for ln in script_text[s0:s1].splitlines()
            )
            ns_dec: dict[str, object] = {}
            exec(dec_src, ns_dec)
            dec_script = str(ns_dec["_decimate_tar_script"])

            buf = _io.BytesIO()
            with _tarfile.open(fileobj=buf, mode="w") as tf:
                for rel_name, arr in (
                    ("s/a.muq.npy", _np.arange(20, dtype=_np.float16).reshape(10, 2)),
                    (
                        "s/b.omar_rq.npy",
                        _np.arange(24, dtype=_np.float32).reshape(6, 2, 2),
                    ),
                    ("s/c.muq.npy", _np.ones((1, 4), dtype=_np.float16)),
                    ("s/d.muq.npy", _np.arange(6, dtype=_np.float32)),
                ):
                    b_arr = _io.BytesIO()
                    _np.save(b_arr, arr)
                    data_bytes = b_arr.getvalue()
                    info = _tarfile.TarInfo(rel_name)
                    info.size = len(data_bytes)
                    tf.addfile(info, _io.BytesIO(data_bytes))
                txt_info = _tarfile.TarInfo("s/meta.txt")
                txt_info.size = 2
                tf.addfile(txt_info, _io.BytesIO(b"ok"))

            out_root = tmp / "dec_out"
            out_root.mkdir()
            run_dec = subprocess.run(
                [sys.executable, "-c", dec_script, str(out_root), "2"],
                input=buf.getvalue(),
                capture_output=True,
                check=False,
            )
            self.assertEqual(run_dec.returncode, 0, msg=run_dec.stderr.decode())
            a_out = _np.load(out_root / "s/a.muq.npy")
            self.assertEqual(a_out.shape, (5, 2))
            self.assertEqual(a_out.dtype, _np.float16)
            b_out = _np.load(out_root / "s/b.omar_rq.npy")
            self.assertEqual(b_out.shape, (3, 2, 2))
            c_out = _np.load(out_root / "s/c.muq.npy")
            self.assertEqual(c_out.shape, (1, 4))
            d_out = _np.load(out_root / "s/d.muq.npy")
            self.assertEqual(d_out.shape, (6,))
            self.assertEqual((out_root / "s/meta.txt").read_text(), "ok")
            # No leftover .tmp files.
            self.assertEqual(list(out_root.rglob("*.tmp")), [])

            # Path traversal and corrupt .npy both fail cleanly with zero leftover .tmp.
            for bad_name, bad_payload in (
                ("../escape.muq.npy", b"x"),
                ("s/corrupt.muq.npy", b"not-a-valid-npy"),
            ):
                bad_buf = _io.BytesIO()
                with _tarfile.open(fileobj=bad_buf, mode="w") as tf:
                    info = _tarfile.TarInfo(bad_name)
                    info.size = len(bad_payload)
                    tf.addfile(info, _io.BytesIO(bad_payload))
                run_bad = subprocess.run(
                    [sys.executable, "-c", dec_script, str(out_root), "2"],
                    input=bad_buf.getvalue(),
                    capture_output=True,
                    check=False,
                )
                self.assertNotEqual(run_bad.returncode, 0)
                self.assertEqual(list(out_root.rglob("*.tmp")), [])
