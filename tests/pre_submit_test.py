from __future__ import annotations

import pathlib
import subprocess
import sys
import unittest
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pre_submit  # noqa: E402


class PreSubmitTest(unittest.TestCase):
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
        base_argv = ["--fast", "--skip-ruff", "--skip-pyright"]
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

    def test_default_python_never_picks_exe_on_linux_and_build_step_env(self) -> None:
        import os
        import tempfile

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

    def test_targeted_tests_flags_and_missing_torch_guard(self) -> None:
        seen_cmds: list[list[str]] = []

        def _fake_run_step(label, cmd, *, cwd, env=None):
            del label, cwd, env
            seen_cmds.append(cmd)

        with (
            mock.patch.object(
                pre_submit,
                "_has_module",
                side_effect=lambda _py, mod: mod != "torch",
            ),
            self.assertRaises(SystemExit) as ctx,
        ):
            pre_submit.main(
                [
                    "--skip-install",
                    "--skip-ruff",
                    "--skip-pyright",
                    "--skip-nbmake",
                    "--skip-test-diff-check",
                    "--tests",
                    "tests/pre_submit_test.py",
                ]
            )
        self.assertEqual(ctx.exception.code, 1)

        with (
            mock.patch.object(pre_submit, "_has_module", return_value=True),
            mock.patch.object(pre_submit, "_run_step", side_effect=_fake_run_step),
        ):
            pre_submit.main(
                [
                    "--skip-install",
                    "--skip-ruff",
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
            mock.patch.object(pre_submit, "_has_module", return_value=True),
            mock.patch.object(pre_submit, "_run_step", side_effect=_fake_run_step),
        ):
            pre_submit.main(
                [
                    "--skip-install",
                    "--skip-ruff",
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
                "--no-cov",
            ],
        )


if __name__ == "__main__":
    unittest.main()
