from __future__ import annotations

import ast
import contextlib
import io
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pre_submit


class PreSubmitTest(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ, {"STEPCOVNET_NO_EXT4_MIRROR": "1"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_find_code_changes_without_tests(self) -> None:
        self.assertEqual(
            pre_submit.find_code_changes_without_tests(["src/stepcovnet/foo.py"]),
            ["src/stepcovnet/foo.py"],
        )
        self.assertEqual(
            pre_submit.find_code_changes_without_tests(["scripts/foo.py"]),
            ["scripts/foo.py"],
        )
        self.assertEqual(
            pre_submit.find_code_changes_without_tests(
                ["src/stepcovnet/foo.py", "tests/foo_test.py"]
            ),
            [],
        )
        self.assertEqual(
            pre_submit.find_code_changes_without_tests(
                ["docs/a.md", "configs/x.json", "scripts/foo.sh"]
            ),
            [],
        )
        self.assertEqual(
            pre_submit.find_code_changes_without_tests(["src\\stepcovnet\\a.py"]),
            ["src/stepcovnet/a.py"],
        )

    def test_git_changed_paths_parses_porcelain_and_skips_deletes(self) -> None:
        porcelain = "\n".join(
            [
                " M src/stepcovnet/a.py",
                "?? tests/a_test.py",
                "R  scripts/old.py -> scripts/new.py",
                " D src/stepcovnet/removed.py",
                "D  scripts/deleted.py",
                '?? "scripts/quoted path.py"',
            ]
        )
        completed = subprocess.CompletedProcess(
            args=["git", "status", "--porcelain", "-uall"],
            returncode=0,
            stdout=porcelain,
            stderr="",
        )
        with mock.patch.object(
            pre_submit.subprocess,
            "run",
            autospec=True,
            return_value=completed,
        ) as mock_run:
            paths = pre_submit.git_changed_paths(REPO_ROOT)

        mock_run.assert_called_once()
        self.assertEqual(
            paths,
            [
                "src/stepcovnet/a.py",
                "tests/a_test.py",
                "scripts/new.py",
                "scripts/quoted path.py",
            ],
        )

    def test_git_changed_paths_returns_empty_on_git_error(self) -> None:
        completed = subprocess.CompletedProcess(
            args=["git", "status", "--porcelain", "-uall"],
            returncode=128,
            stdout="",
            stderr="fatal: not a git repository",
        )
        with mock.patch.object(
            pre_submit.subprocess,
            "run",
            autospec=True,
            return_value=completed,
        ):
            self.assertEqual(pre_submit.git_changed_paths(REPO_ROOT), [])

    def test_main_test_diff_check_gate_under_fast(self) -> None:
        base_argv = [
            "--fast",
            "--skip-ruff",
            "--skip-file-size",
            "--skip-mock-hygiene",
            "--skip-pragma-hygiene",
            "--skip-magic-math",
            "--skip-workflow-audit",
            "--skip-pyright",
        ]
        with (
            mock.patch.object(
                pre_submit,
                "git_changed_paths",
                autospec=True,
                return_value=["src/stepcovnet/a.py"],
            ),
            self.assertRaises(SystemExit) as ctx,
        ):
            pre_submit.main(base_argv)
        self.assertEqual(ctx.exception.code, 1)

        with mock.patch.object(
            pre_submit,
            "git_changed_paths",
            autospec=True,
            return_value=["src/stepcovnet/a.py", "tests/a_test.py"],
        ):
            pre_submit.main(base_argv)

        with mock.patch.object(
            pre_submit,
            "git_changed_paths",
            autospec=True,
            return_value=["src/stepcovnet/a.py"],
        ):
            pre_submit.main([*base_argv, "--skip-test-diff-check"])

    def test_main_blocks_heavy_checks_under_active_training_low_ram(self) -> None:
        argv = [
            "--fast",
            "--skip-ruff",
            "--skip-file-size",
            "--skip-mock-hygiene",
            "--skip-pragma-hygiene",
            "--skip-magic-math",
            "--skip-workflow-audit",
            "--skip-test-diff-check",
        ]
        with (
            mock.patch.object(
                pre_submit,
                "_find_active_local_training_pids",
                return_value=[(99999, "train_selection.py")],
                autospec=True,
            ),
            mock.patch.object(
                pre_submit,
                "_get_available_memory_bytes",
                return_value=int(3.5 * 1024**3),
                autospec=True,
            ),
            mock.patch.object(pre_submit, "_run_step", autospec=True) as mock_run,
            self.assertRaises(SystemExit) as ctx,
        ):
            pre_submit.main(argv)
        self.assertEqual(ctx.exception.code, 1)
        mock_run.assert_not_called()

        with (
            mock.patch.object(
                pre_submit,
                "_find_active_local_training_pids",
                return_value=[(99999, "train_selection.py")],
                autospec=True,
            ),
            mock.patch.object(
                pre_submit,
                "_get_available_memory_bytes",
                return_value=int(3.5 * 1024**3),
                autospec=True,
            ),
            mock.patch.object(pre_submit, "_run_step", autospec=True) as mock_run,
        ):
            pre_submit.main([*argv, "--allow-under-training"])
        mock_run.assert_called_once()

    def test_default_python_never_picks_exe_on_linux_and_build_step_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            win_py = root / "venv" / "Scripts" / "python.exe"
            win_py.parent.mkdir(parents=True)
            win_py.write_text("", encoding="utf-8")
            wsl_py = root / "wsl_venv" / "bin" / "python"
            wsl_py.parent.mkdir(parents=True)
            wsl_py.write_text("", encoding="utf-8")

            with (
                mock.patch.object(pre_submit.sys, "platform", "linux"),
                mock.patch.dict(
                    os.environ,
                    {"STEPCOVNET_WSL_PYTHON": str(wsl_py)},
                    clear=False,
                ),
            ):
                for k in (
                    "ONEDNN_MAX_CPU_ISA",
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                ):
                    os.environ.pop(k, None)
                self.assertEqual(pre_submit._default_python(root), wsl_py)
                env_tests = pre_submit._build_step_env(for_tests=True, allow_gpu=False)
                self.assertEqual(env_tests["CUDA_VISIBLE_DEVICES"], "")
                self.assertEqual(env_tests["ONEDNN_MAX_CPU_ISA"], "AVX2")
                self.assertEqual(env_tests["OMP_NUM_THREADS"], "1")
                self.assertEqual(env_tests["MKL_NUM_THREADS"], "1")
                self.assertEqual(env_tests["OPENBLAS_NUM_THREADS"], "1")
                self.assertEqual(env_tests["STEPCOVNET_WSL_GPU_ENV"], "1")
                self.assertEqual(env_tests["STEPCOVNET_IN_WSL"], "1")

            with mock.patch.object(pre_submit.sys, "platform", "win32"):
                self.assertEqual(pre_submit._default_python(root), win_py)

    def test_build_step_env_prepends_worktree_src_to_pythonpath(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            expected_prefix = [str(root / "src"), str(root)]

            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("PYTHONPATH", None)
                env_base = pre_submit._build_step_env(
                    for_tests=False, allow_gpu=False, root=root
                )
                env_tests = pre_submit._build_step_env(
                    for_tests=True, allow_gpu=False, root=root
                )
            self.assertEqual(env_base["PYTHONPATH"], os.pathsep.join(expected_prefix))
            self.assertEqual(env_tests["PYTHONPATH"], os.pathsep.join(expected_prefix))

            existing = os.pathsep.join(
                ["/other/checkout/src", str(root / "src"), "/extra/lib"]
            )
            with mock.patch.dict(os.environ, {"PYTHONPATH": existing}, clear=False):
                env_merged = pre_submit._build_step_env(
                    for_tests=False, allow_gpu=False, root=root
                )
            self.assertEqual(
                env_merged["PYTHONPATH"].split(os.pathsep),
                [str(root / "src"), str(root), "/other/checkout/src", "/extra/lib"],
            )

            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("PYTHONPATH", None)
                env_default = pre_submit._build_step_env(
                    for_tests=False, allow_gpu=False
                )
            self.assertEqual(
                env_default["PYTHONPATH"].split(os.pathsep),
                [str(REPO_ROOT / "src"), str(REPO_ROOT)],
            )

    def test_targeted_tests_flags_and_missing_torch_guard(self) -> None:
        seen_cmds: list[list[str]] = []

        def _fake_run_step(label, cmd, *, cwd, env=None):
            del label, cwd, env
            seen_cmds.append(cmd)

        with (
            mock.patch.object(
                pre_submit,
                "_find_active_local_training_pids",
                return_value=[],
                autospec=True,
            ),
            mock.patch.object(
                pre_submit,
                "_has_module",
                side_effect=lambda _py, mod: mod != "torch",
                autospec=True,
            ),
            self.assertRaises(SystemExit) as ctx,
        ):
            pre_submit.main(
                [
                    "--skip-install",
                    "--skip-ruff",
                    "--skip-file-size",
                    "--skip-mock-hygiene",
                    "--skip-pragma-hygiene",
                    "--skip-magic-math",
                    "--skip-workflow-audit",
                    "--skip-pyright",
                    "--skip-nbmake",
                    "--skip-test-diff-check",
                    "--tests",
                    "tests/pre_submit_test.py",
                ]
            )
        self.assertEqual(ctx.exception.code, 1)

        with (
            mock.patch.object(
                pre_submit,
                "_find_active_local_training_pids",
                return_value=[],
                autospec=True,
            ),
            mock.patch.object(
                pre_submit, "_has_module", return_value=True, autospec=True
            ),
            mock.patch.object(
                pre_submit,
                "_resolve_xdist_workers",
                return_value="auto",
                autospec=True,
            ),
            mock.patch.object(
                pre_submit, "_run_step", side_effect=_fake_run_step, autospec=True
            ),
        ):
            pre_submit.main(
                [
                    "--skip-install",
                    "--skip-ruff",
                    "--skip-file-size",
                    "--skip-mock-hygiene",
                    "--skip-pragma-hygiene",
                    "--skip-magic-math",
                    "--skip-workflow-audit",
                    "--skip-pyright",
                    "--skip-nbmake",
                    "--skip-test-diff-check",
                    "--tests",
                    "tests/pre_submit_test.py",
                    "-k",
                    "test_default_python",
                    "--no-cov",
                    "--python",
                    "/usr/bin/python3",
                ]
            )
        self.assertEqual(len(seen_cmds), 1)
        self.assertEqual(
            seen_cmds[0],
            [
                "/usr/bin/python3",
                "-m",
                "pytest",
                "tests/pre_submit_test.py",
                "-k",
                "test_default_python",
                "--no-cov",
            ],
        )

        seen_cmds.clear()
        with (
            mock.patch.object(
                pre_submit,
                "_find_active_local_training_pids",
                return_value=[],
                autospec=True,
            ),
            mock.patch.object(
                pre_submit, "_has_module", return_value=True, autospec=True
            ),
            mock.patch.object(
                pre_submit,
                "_resolve_xdist_workers",
                return_value="auto",
                autospec=True,
            ),
            mock.patch.object(
                pre_submit, "git_changed_paths", return_value=[], autospec=True
            ),
            mock.patch.object(
                pre_submit, "_run_step", side_effect=_fake_run_step, autospec=True
            ),
        ):
            pre_submit.main(
                [
                    "--skip-install",
                    "--skip-ruff",
                    "--skip-file-size",
                    "--skip-mock-hygiene",
                    "--skip-pragma-hygiene",
                    "--skip-magic-math",
                    "--skip-workflow-audit",
                    "--skip-pyright",
                    "--skip-nbmake",
                    "--skip-test-diff-check",
                    "--no-cov",
                    "--python",
                    "/usr/bin/python3",
                ]
            )
        self.assertEqual(len(seen_cmds), 1)
        self.assertEqual(
            seen_cmds[0],
            [
                "/usr/bin/python3",
                "-m",
                "pytest",
                "-n",
                "auto",
                "--dist=worksteal",
                "tests/",
                "--durations=5",
                "--no-cov",
            ],
        )

    def test_xdist_enabled_for_directory_and_multi_file_targets(self) -> None:
        seen_cmds: list[list[str]] = []

        def _fake_run_step(_label: str, cmd: list[str], *, cwd=None, env=None) -> None:
            del cwd, env
            seen_cmds.append(cmd)

        common_flags = [
            "--skip-install",
            "--skip-ruff",
            "--skip-file-size",
            "--skip-mock-hygiene",
            "--skip-pragma-hygiene",
            "--skip-magic-math",
            "--skip-workflow-audit",
            "--skip-pyright",
            "--skip-nbmake",
            "--skip-test-diff-check",
            "--no-cov",
            "--python",
            "/usr/bin/python3",
        ]
        with (
            mock.patch.object(
                pre_submit,
                "_find_active_local_training_pids",
                return_value=[],
                autospec=True,
            ),
            mock.patch.object(
                pre_submit, "_has_module", return_value=True, autospec=True
            ),
            mock.patch.object(
                pre_submit,
                "_resolve_xdist_workers",
                return_value="auto",
                autospec=True,
            ),
            mock.patch.object(
                pre_submit, "_run_step", side_effect=_fake_run_step, autospec=True
            ),
        ):
            pre_submit.main(
                [*common_flags, "--tests", "tests/stage1/", "tests/stage2/"]
            )
            pre_submit.main([*common_flags, "--tests", "tests/stage1"])

        self.assertEqual(
            seen_cmds,
            [
                [
                    "/usr/bin/python3",
                    "-m",
                    "pytest",
                    "-n",
                    "auto",
                    "--dist=worksteal",
                    "tests/stage1/",
                    "tests/stage2/",
                    "--no-cov",
                ],
                [
                    "/usr/bin/python3",
                    "-m",
                    "pytest",
                    "-n",
                    "auto",
                    "--dist=worksteal",
                    "tests/stage1",
                    "--no-cov",
                ],
            ],
        )

    def test_slow_unit_test_warning_budget(self) -> None:
        base_args = [
            "--skip-install",
            "--skip-ruff",
            "--skip-file-size",
            "--skip-mock-hygiene",
            "--skip-pragma-hygiene",
            "--skip-magic-math",
            "--skip-workflow-audit",
            "--skip-pyright",
            "--skip-nbmake",
            "--skip-test-diff-check",
            "--no-cov",
            "--skip-changed-cov",
            "--python",
            "/usr/bin/python3",
        ]

        err_slow = io.StringIO()
        with (
            mock.patch.object(
                pre_submit,
                "_find_active_local_training_pids",
                return_value=[],
                autospec=True,
            ),
            mock.patch.object(
                pre_submit, "_has_module", return_value=True, autospec=True
            ),
            mock.patch.object(pre_submit, "_run_step", autospec=True),
            mock.patch.object(
                pre_submit.time, "monotonic", side_effect=[10.0, 71.5], autospec=True
            ),
            contextlib.redirect_stderr(err_slow),
        ):
            pre_submit.main(base_args)
        self.assertIn(
            "[WARN] Unit tests took 61.5s (> 60s budget); inspect slowest tests above.",
            err_slow.getvalue(),
        )

        err_fast = io.StringIO()
        with (
            mock.patch.object(
                pre_submit,
                "_find_active_local_training_pids",
                return_value=[],
                autospec=True,
            ),
            mock.patch.object(
                pre_submit, "_has_module", return_value=True, autospec=True
            ),
            mock.patch.object(pre_submit, "_run_step", autospec=True),
            mock.patch.object(
                pre_submit.time, "monotonic", side_effect=[10.0, 69.0], autospec=True
            ),
            contextlib.redirect_stderr(err_fast),
        ):
            pre_submit.main(base_args)
        self.assertNotIn("[WARN]", err_fast.getvalue())

        err_disabled = io.StringIO()
        with (
            mock.patch.object(
                pre_submit,
                "_find_active_local_training_pids",
                return_value=[],
                autospec=True,
            ),
            mock.patch.object(
                pre_submit, "_has_module", return_value=True, autospec=True
            ),
            mock.patch.object(pre_submit, "_run_step", autospec=True),
            mock.patch.object(
                pre_submit.time, "monotonic", side_effect=[10.0, 200.0], autospec=True
            ),
            contextlib.redirect_stderr(err_disabled),
        ):
            pre_submit.main([*base_args, "--warn-test-seconds", "0"])
        self.assertNotIn("[WARN]", err_disabled.getvalue())

    def test_conftest_sharding_partition_and_validation(self) -> None:
        import types

        import pytest

        from tests import conftest as tests_conftest

        items = [
            *(
                types.SimpleNamespace(nodeid=f"tests/itgpt/arch_families_test.py::t{i}")
                for i in range(9)
            ),
            *(
                types.SimpleNamespace(nodeid=f"tests/serde_test.py::s{i}")
                for i in range(15)
            ),
        ]
        shards = [
            tests_conftest.partition_and_interleave_items(
                items,  # type: ignore[arg-type]
                n_buckets=4,
                shard_index=idx,
                shard_count=4,
            )
            for idx in range(1, 5)
        ]
        seen = [it.nodeid for shard in shards for it in shard]
        self.assertEqual(len(seen), len(items))
        self.assertEqual(set(seen), {it.nodeid for it in items})
        heavy_counts = [
            sum(1 for it in shard if "arch_families_test.py" in it.nodeid)
            for shard in shards
        ]
        self.assertEqual(max(heavy_counts) - min(heavy_counts), 1)
        self.assertEqual(sum(heavy_counts), 9)

        with self.assertRaises(pytest.UsageError):
            tests_conftest.partition_and_interleave_items(
                items,  # type: ignore[arg-type]
                shard_index=5,
                shard_count=4,
            )

        periodic_heavy = [
            types.SimpleNamespace(nodeid=f"tests/itgpt/arch_families_test.py::case{i}")
            for i in range(16)
        ]
        periodic_shards = [
            tests_conftest.partition_and_interleave_items(
                periodic_heavy,  # type: ignore[arg-type]
                n_buckets=4,
                shard_index=idx,
                shard_count=4,
            )
            for idx in range(1, 5)
        ]
        stride4_shards = [
            idx
            for idx, shard in enumerate(periodic_shards)
            for it in shard
            if it.nodeid.endswith(("case3", "case7", "case11", "case15"))
        ]
        self.assertEqual(len(set(stride4_shards)), 4)

    def test_file_size_audit_step_under_fast_and_skip_flag(self) -> None:
        seen_cmds: list[list[str]] = []

        def _fake_run_step(label, cmd, *, cwd, env=None):
            del label, cwd, env
            seen_cmds.append(cmd)

        with mock.patch.object(
            pre_submit, "_run_step", side_effect=_fake_run_step, autospec=True
        ):
            pre_submit.main(
                [
                    "--fast",
                    "--skip-ruff",
                    "--skip-pyright",
                    "--skip-test-diff-check",
                    "--python",
                    "/usr/bin/python3",
                ]
            )
        self.assertEqual(
            seen_cmds,
            [
                ["/usr/bin/python3", "scripts/audit_file_sizes.py", "--changed"],
                ["/usr/bin/python3", "scripts/audit_test_mocks.py"],
                ["/usr/bin/python3", "scripts/audit_pragma_hygiene.py"],
                ["/usr/bin/python3", "scripts/audit_magic_math.py"],
                ["/usr/bin/python3", "scripts/audit_workflows.py"],
            ],
        )

        seen_cmds.clear()
        with mock.patch.object(
            pre_submit, "_run_step", side_effect=_fake_run_step, autospec=True
        ):
            pre_submit.main(
                [
                    "--fast",
                    "--skip-ruff",
                    "--skip-file-size",
                    "--skip-mock-hygiene",
                    "--skip-pragma-hygiene",
                    "--skip-magic-math",
                    "--skip-workflow-audit",
                    "--skip-pyright",
                    "--skip-test-diff-check",
                    "--python",
                    "/usr/bin/python3",
                ]
            )
        self.assertEqual(seen_cmds, [])

    def test_coverage_ratchet_runs_only_on_full_coverage_run(self) -> None:
        seen_cmds: list[list[str]] = []
        seen_envs: list[dict[str, str] | None] = []

        def _fake_subprocess_run(cmd, **kwargs):
            seen_cmds.append(list(cmd))
            env = kwargs.get("env")
            seen_envs.append(dict(env) if isinstance(env, dict) else None)
            return subprocess.CompletedProcess(args=cmd, returncode=0)

        base_args = [
            "--skip-install",
            "--skip-ruff",
            "--skip-file-size",
            "--skip-mock-hygiene",
            "--skip-pragma-hygiene",
            "--skip-magic-math",
            "--skip-workflow-audit",
            "--skip-pyright",
            "--skip-nbmake",
            "--skip-test-diff-check",
            "--allow-under-training",
            "--python",
            "/usr/bin/python3",
        ]
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(
                pre_submit.subprocess,
                "run",
                side_effect=_fake_subprocess_run,
                autospec=True,
            ),
            mock.patch.object(
                pre_submit, "git_changed_paths", return_value=[], autospec=True
            ),
        ):
            os.environ.pop("COVERAGE_FILE", None)
            pre_submit.main(base_args)
            self.assertEqual(
                seen_cmds[-1],
                ["/usr/bin/python3", "scripts/audit_coverage_ratchet.py"],
            )
            pytest_idx = next(
                i
                for i, cmd in enumerate(seen_cmds)
                if cmd[1:3] == ["-m", "pytest"] and "--cov-report=xml" in cmd
            )
            pytest_env = seen_envs[pytest_idx]
            assert pytest_env is not None
            self.assertIn("stepcovnet_cov_", pytest_env["COVERAGE_FILE"])
            for extra in (
                ["--tests", "tests/pre_submit_test.py"],
                ["-k", "test_default_python"],
                ["--no-cov"],
            ):
                seen_cmds.clear()
                pre_submit.main([*base_args, *extra])
                self.assertFalse(
                    any(
                        "audit_coverage_ratchet.py" in tok
                        for cmd in seen_cmds
                        for tok in cmd
                    )
                )

    def test_resolve_xdist_workers_caps_high_core_low_ram_host(self) -> None:
        base_env = {
            k: v for k, v in os.environ.items() if k != "STEPCOVNET_PYTEST_WORKERS"
        }
        with mock.patch.dict(os.environ, base_env, clear=True):
            with (
                mock.patch.object(os, "cpu_count", return_value=12, autospec=True),
                mock.patch.object(
                    pre_submit,
                    "_get_total_memory_bytes",
                    return_value=15 * 1024**3,
                    autospec=True,
                ),
                mock.patch.object(
                    pre_submit,
                    "_get_available_memory_bytes",
                    return_value=None,
                    autospec=True,
                ),
            ):
                self.assertEqual(pre_submit._resolve_xdist_workers(), "4")

            with (
                mock.patch.object(os, "cpu_count", return_value=12, autospec=True),
                mock.patch.object(
                    pre_submit,
                    "_get_total_memory_bytes",
                    return_value=15 * 1024**3,
                    autospec=True,
                ),
                mock.patch.object(
                    pre_submit,
                    "_get_available_memory_bytes",
                    return_value=7 * 1024**3,
                    autospec=True,
                ),
            ):
                self.assertEqual(pre_submit._resolve_xdist_workers(), "2")

            with (
                mock.patch.object(os, "cpu_count", return_value=4, autospec=True),
                mock.patch.object(
                    pre_submit,
                    "_get_total_memory_bytes",
                    return_value=16 * 1024**3,
                    autospec=True,
                ),
                mock.patch.object(
                    pre_submit,
                    "_get_available_memory_bytes",
                    return_value=13 * 1024**3,
                    autospec=True,
                ),
            ):
                self.assertEqual(pre_submit._resolve_xdist_workers(), "auto")

            with (
                mock.patch.object(os, "cpu_count", return_value=12, autospec=True),
                mock.patch.object(
                    pre_submit,
                    "_get_total_memory_bytes",
                    return_value=None,
                    autospec=True,
                ),
                mock.patch.object(
                    pre_submit,
                    "_get_available_memory_bytes",
                    return_value=None,
                    autospec=True,
                ),
            ):
                self.assertEqual(pre_submit._resolve_xdist_workers(), "auto")

        with mock.patch.dict(os.environ, {"STEPCOVNET_PYTEST_WORKERS": "3"}):
            self.assertEqual(pre_submit._resolve_xdist_workers(), "3")

    def test_parallel_pytest_failure_emits_mem_and_non_transient_diagnosis(
        self,
    ) -> None:
        buf = io.StringIO()
        with (
            mock.patch.object(
                pre_submit,
                "_get_available_memory_bytes",
                return_value=4 * 1024**3,
                autospec=True,
            ),
            mock.patch.object(
                pre_submit,
                "_get_total_memory_bytes",
                return_value=15 * 1024**3,
                autospec=True,
            ),
            contextlib.redirect_stderr(buf),
        ):
            pre_submit._print_xdist_failure_diagnosis(workers="4", returncode=1)
        out = buf.getvalue()
        self.assertIn("[PRE-SUBMIT FAILURE] pytest -n 4 exited 1", out)
        self.assertIn("MemAvailable=4.00 GiB", out)
        self.assertIn("do NOT dismiss as transient/flaky", out)

    def test_is_wsl_drvfs_and_slow_test_mnt_hint(self) -> None:
        with mock.patch.object(pre_submit.sys, "platform", "linux"):
            self.assertTrue(
                pre_submit._is_wsl_drvfs(pathlib.Path("/mnt/c/Users/dev/StepCOVNet"))
            )
            self.assertTrue(pre_submit._is_wsl_drvfs(pathlib.Path("/mnt/d")))
            self.assertFalse(pre_submit._is_wsl_drvfs(pathlib.Path("/home/user/repo")))
            self.assertFalse(pre_submit._is_wsl_drvfs(pathlib.Path("/mnt/wsl/repo")))
        with mock.patch.object(pre_submit.sys, "platform", "win32"):
            self.assertFalse(
                pre_submit._is_wsl_drvfs(pathlib.Path("/mnt/c/Users/dev/StepCOVNet"))
            )

        base_args = [
            "--skip-install",
            "--skip-ruff",
            "--skip-file-size",
            "--skip-mock-hygiene",
            "--skip-pragma-hygiene",
            "--skip-magic-math",
            "--skip-workflow-audit",
            "--skip-pyright",
            "--skip-nbmake",
            "--skip-test-diff-check",
            "--no-cov",
            "--skip-changed-cov",
            "--python",
            "/usr/bin/python3",
        ]
        err = io.StringIO()
        with (
            mock.patch.object(
                pre_submit,
                "_find_active_local_training_pids",
                return_value=[],
                autospec=True,
            ),
            mock.patch.object(
                pre_submit, "_has_module", return_value=True, autospec=True
            ),
            mock.patch.object(pre_submit, "_run_step", autospec=True),
            mock.patch.object(
                pre_submit, "_is_wsl_drvfs", return_value=True, autospec=True
            ),
            mock.patch.object(
                pre_submit.time, "monotonic", side_effect=[0.0, 75.0], autospec=True
            ),
            contextlib.redirect_stderr(err),
        ):
            pre_submit.main(base_args)
        self.assertIn("[HINT] Repo is on WSL /mnt/* (9P/v9fs)", err.getvalue())
        self.assertIn("bash scripts/wsl_setup_ext4_workspace.sh", err.getvalue())

    def test_match_local_training_script_filters_remote_and_wrappers(self) -> None:
        self.assertIsNone(
            pre_submit._match_local_training_script(
                [
                    "bash",
                    "scripts/colab_run_remote.sh",
                    "--script",
                    "scripts/train_itgpt_placement.py",
                    "--python",
                    "python3",
                ]
            )
        )
        self.assertIsNone(
            pre_submit._match_local_training_script(
                ["python3", "-c", "print('train_itgpt_placement.py')"]
            )
        )
        self.assertIsNone(
            pre_submit._match_local_training_script(
                ["python3", "-m", "pytest", "tests/train_selection_test.py"]
            )
        )
        self.assertIsNone(
            pre_submit._match_local_training_script(
                ["python3", "scripts/watch_run_perf.py", "train_itgpt_placement.py"]
            )
        )
        self.assertIsNone(
            pre_submit._match_local_training_script(
                [
                    "python3",
                    "scripts/colab_run_remote.py",
                    "--script",
                    "scripts/train_selection.py",
                ]
            )
        )
        self.assertEqual(
            pre_submit._match_local_training_script(
                [
                    "/venv/bin/python",
                    "scripts/train_itgpt_placement.py",
                    "--epochs",
                    "5",
                ]
            ),
            "train_itgpt_placement.py",
        )
        self.assertEqual(
            pre_submit._match_local_training_script(
                [
                    "python3",
                    "-u",
                    "-W",
                    "ignore",
                    "scripts/train_selection.py",
                    "-c",
                    "cfg.json",
                ]
            ),
            "train_selection.py",
        )

    def test_find_active_local_training_pids_parses_nul_argv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = pathlib.Path(tmp)
            remote_pid = proc_root / "2001"
            remote_pid.mkdir()
            (remote_pid / "cmdline").write_bytes(
                b"bash\x00scripts/colab_run_remote.sh\x00--script\x00"
                b"scripts/train_itgpt_placement.py\x00--python\x00python3\x00"
            )
            local_pid = proc_root / "2002"
            local_pid.mkdir()
            (local_pid / "cmdline").write_bytes(
                b"/venv/bin/python3\x00-u\x00scripts/train_itgpt_placement.py\x00"
            )
            orig_path = pre_submit.pathlib.Path

            def _fake_path(arg: str | os.PathLike[str]) -> pathlib.Path:
                return proc_root if str(arg) == "/proc" else orig_path(arg)

            with mock.patch.object(
                pre_submit.pathlib, "Path", side_effect=_fake_path, autospec=True
            ):
                found = pre_submit._find_active_local_training_pids()
            self.assertEqual(found, [(2002, "train_itgpt_placement.py")])

    def test_changed_file_coverage_gate_helpers_and_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            a = root / "src" / "stepcovnet" / "pkg" / "a.py"
            b = root / "src" / "stepcovnet" / "pkg" / "sub" / "b.py"
            a.parent.mkdir(parents=True)
            b.parent.mkdir(parents=True)
            a.write_text("x = 1\n", encoding="utf-8")
            b.write_text("y = 2\n", encoding="utf-8")

            found = pre_submit.find_changed_src_paths(
                [
                    "src/stepcovnet/pkg/a.py",
                    "src\\stepcovnet\\pkg\\sub\\b.py",
                    "src/stepcovnet/pkg/missing.py",
                    "src/stepcovnet/pkg/data.json",
                    "tests/pkg/a_test.py",
                    "scripts/tool.py",
                ],
                root=root,
            )
            self.assertEqual(
                found,
                ["src/stepcovnet/pkg/a.py", "src/stepcovnet/pkg/sub/b.py"],
            )
            self.assertEqual(
                pre_submit._changed_cov_dirs(found),
                ["src/stepcovnet/pkg"],
            )
            cfg_file = pre_submit._write_changed_cov_config(root, found)
            cfg_text = cfg_file.read_text(encoding="utf-8")
            self.assertIn(
                f"data_file = {(root.resolve() / '.coverage').as_posix()}",
                cfg_text,
            )

            seen_cmds: list[list[str]] = []

            def _fake_subprocess_run(cmd, **_kwargs):
                seen_cmds.append(list(cmd))
                return subprocess.CompletedProcess(args=cmd, returncode=0)

            base_args = [
                "--skip-install",
                "--skip-ruff",
                "--skip-file-size",
                "--skip-mock-hygiene",
                "--skip-pragma-hygiene",
                "--skip-magic-math",
                "--skip-workflow-audit",
                "--skip-pyright",
                "--skip-nbmake",
                "--skip-test-diff-check",
                "--allow-under-training",
                "--no-cov",
                "--python",
                "/usr/bin/python3",
            ]
            with (
                mock.patch.object(
                    pre_submit.subprocess,
                    "run",
                    side_effect=_fake_subprocess_run,
                    autospec=True,
                ),
                mock.patch.object(
                    pre_submit,
                    "find_changed_src_paths",
                    return_value=["src/stepcovnet/generator/groove_radar.py"],
                    autospec=True,
                ),
                mock.patch.object(
                    pre_submit,
                    "git_changed_paths",
                    return_value=["src/stepcovnet/generator/groove_radar.py"],
                    autospec=True,
                ) as mock_git,
            ):
                pre_submit.main(base_args)
                mock_git.assert_called_once_with(
                    pre_submit._repo_root(), diff_base="origin/master"
                )
                pytest_cmds = [c for c in seen_cmds if c[1:3] == ["-m", "pytest"]]
                self.assertEqual(len(pytest_cmds), 1)
                cmd = pytest_cmds[0]
                self.assertNotIn("--no-cov", cmd)
                self.assertIn("--cov=src/stepcovnet/generator", cmd)
                self.assertIn("--cov-branch", cmd)
                self.assertIn("--cov-report=term-missing", cmd)
                self.assertIn("--cov-fail-under=100", cmd)
                self.assertTrue(any(tok.startswith("--cov-config=") for tok in cmd))

                seen_cmds.clear()
                pre_submit.main([*base_args, "--skip-changed-cov"])
                pytest_cmds = [c for c in seen_cmds if c[1:3] == ["-m", "pytest"]]
                self.assertEqual(len(pytest_cmds), 1)
                self.assertIn("--no-cov", pytest_cmds[0])
                self.assertFalse(any(tok.startswith("--cov") for tok in pytest_cmds[0]))

    def test_changed_file_coverage_gate_catches_uncovered_branch_unmocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            mod_dir = root / "src" / "stepcovnet_cov_probe"
            mod_dir.mkdir(parents=True)
            (mod_dir / "__init__.py").write_text("", encoding="utf-8")
            mod_file = mod_dir / "sample.py"
            mod_file.write_text(
                "def classify(x: int) -> str:\n"
                "    if x > 0:\n"
                "        return 'pos'\n"
                "    return 'nonpos'\n",
                encoding="utf-8",
            )
            test_file = root / "sample_test.py"
            test_file.write_text(
                "from stepcovnet_cov_probe.sample import classify\n"
                "def test_pos_only():\n"
                "    assert classify(1) == 'pos'\n",
                encoding="utf-8",
            )
            rel_mod = "src/stepcovnet_cov_probe/sample.py"
            cov_cfg = pre_submit._write_changed_cov_config(root, [rel_mod])
            env = os.environ.copy()
            env["PYTHONPATH"] = str(root / "src")
            env["CUDA_VISIBLE_DEVICES"] = ""

            fail_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-o",
                    "addopts=-q",
                    f"--cov-config={cov_cfg}",
                    "--cov=src/stepcovnet_cov_probe",
                    "--cov-branch",
                    "--cov-report=term-missing",
                    "--cov-fail-under=100",
                    str(test_file),
                ],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(fail_proc.returncode, 0)
            self.assertIn("sample.py", fail_proc.stdout)
            self.assertIn("4", fail_proc.stdout)

            test_file.write_text(
                "from stepcovnet_cov_probe.sample import classify\n"
                "def test_both():\n"
                "    assert classify(1) == 'pos'\n"
                "    assert classify(0) == 'nonpos'\n",
                encoding="utf-8",
            )
            pass_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-o",
                    "addopts=-q",
                    f"--cov-config={cov_cfg}",
                    "--cov=src/stepcovnet_cov_probe",
                    "--cov-branch",
                    "--cov-report=term-missing",
                    "--cov-fail-under=100",
                    str(test_file),
                ],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                pass_proc.returncode, 0, pass_proc.stdout + pass_proc.stderr
            )
            self.assertIn("100.00%", pass_proc.stdout)

    def test_argparse_help_strings_have_no_unescaped_percent(self) -> None:
        # Python 3.14 validates argparse help % formatting strictly; verify both
        # pre_submit --help rendering and every add_argument(help=...) literal
        # across pre_submit.py, src/, scripts/, and tools/.
        help_buf = io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["pre_submit.py", "--help"]),
            contextlib.redirect_stdout(help_buf),
            self.assertRaises(SystemExit) as ctx,
        ):
            pre_submit.main()
        self.assertEqual(ctx.exception.code, 0)
        self.assertIn("100%", help_buf.getvalue())

        bad_pct = re.compile(r"%(?!\([A-Za-z_][A-Za-z0-9_]*\)[sdfr])")
        roots = [
            REPO_ROOT / "pre_submit.py",
            REPO_ROOT / "src",
            REPO_ROOT / "scripts",
            REPO_ROOT / "tools",
        ]
        py_files: list[pathlib.Path] = []
        for root in roots:
            if root.is_file():
                py_files.append(root)
            elif root.is_dir():
                py_files.extend(sorted(root.rglob("*.py")))

        offenders: list[str] = []
        for path in py_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                fn = node.func
                fn_name = (
                    fn.attr
                    if isinstance(fn, ast.Attribute)
                    else (fn.id if isinstance(fn, ast.Name) else "")
                )
                if fn_name != "add_argument":
                    continue
                for kw in node.keywords:
                    if kw.arg != "help":
                        continue
                    val = kw.value
                    parts: list[tuple[int, str]] = []
                    if isinstance(val, ast.Constant) and isinstance(val.value, str):
                        parts.append((val.lineno, val.value))
                    elif isinstance(val, ast.JoinedStr):
                        for item in val.values:
                            if isinstance(item, ast.Constant) and isinstance(
                                item.value, str
                            ):
                                parts.append((item.lineno, item.value))
                    for lineno, text in parts:
                        # Strip valid %% escapes first, matching argparse formatting.
                        collapsed = text.replace("%%", "")
                        if bad_pct.search(collapsed):
                            rel = path.relative_to(REPO_ROOT)
                            offenders.append(f"{rel}:{lineno}: {text!r}")

        self.assertEqual(
            offenders,
            [],
            "Unescaped '%' in argparse help string(s) (breaks Python 3.14):\n"
            + "\n".join(offenders),
        )

    def test_pyright_uses_threads_and_nbmake_stays_serial(self) -> None:
        seen_cmds: list[list[str]] = []

        def _fake_run(cmd, **_kwargs):
            seen_cmds.append(list(cmd))
            return subprocess.CompletedProcess(args=cmd, returncode=0)

        common = [
            "--skip-install",
            "--skip-ruff",
            "--skip-file-size",
            "--skip-mock-hygiene",
            "--skip-pragma-hygiene",
            "--skip-magic-math",
            "--skip-workflow-audit",
            "--skip-tests",
            "--skip-test-diff-check",
            "--allow-under-training",
            "--python",
            "/usr/bin/python3",
        ]
        with mock.patch.object(
            pre_submit.subprocess, "run", side_effect=_fake_run, autospec=True
        ):
            pre_submit.main(common)
        pyright_cmds = [c for c in seen_cmds if c[1:3] == ["-m", "pyright"]]
        nb_cmds = [c for c in seen_cmds if "--nbmake" in c]
        self.assertEqual(len(pyright_cmds), 1)
        idx = pyright_cmds[0].index("--threads")
        self.assertEqual(pyright_cmds[0][idx : idx + 2], ["--threads", "4"])
        self.assertEqual(len(nb_cmds), 1)
        self.assertNotIn("-n", nb_cmds[0])


if __name__ == "__main__":
    unittest.main()
