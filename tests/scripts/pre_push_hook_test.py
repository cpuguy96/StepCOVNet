from __future__ import annotations

import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PRE_PUSH_HOOK = REPO_ROOT / "scripts" / "git_hooks" / "pre-push"
_GIT_REPO_ENV_VARS: tuple[str, ...] = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
)


def _clean_git_env(env: dict[str, str] | None = None) -> dict[str, str]:
    clean = dict(os.environ if env is None else env)
    for var in _GIT_REPO_ENV_VARS:
        clean.pop(var, None)
    return clean


class PrePushHookTest(unittest.TestCase):
    def _run_hook_with_changed_paths(
        self, changed_paths: list[str]
    ) -> list[str] | None:
        """Run ``scripts/git_hooks/pre-push`` in a temp git repo with fake python."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp) / "repo"
            repo.mkdir()
            args_log = pathlib.Path(tmp) / "pre_submit_args.txt"
            fake_py = pathlib.Path(tmp) / "fake_python.sh"
            fake_py.write_text(
                f"#!/usr/bin/env bash\nprintf '%s\\n' \"$@\" > '{args_log}'\nexit 0\n",
                encoding="utf-8",
            )
            fake_py.chmod(fake_py.stat().st_mode | stat.S_IXUSR)

            def _git(*cmd: str) -> str:
                res = subprocess.run(
                    ["git", *cmd],
                    cwd=repo,
                    env=_clean_git_env(),
                    check=True,
                    capture_output=True,
                    text=True,
                )
                return res.stdout.strip()

            _git("init")
            _git("config", "user.email", "test@example.com")
            _git("config", "user.name", "Test User")
            (repo / "README.md").write_text("init\n", encoding="utf-8")
            _git("add", "README.md")
            _git("commit", "-m", "init")
            base_sha = _git("rev-parse", "HEAD")

            for rel in changed_paths:
                target = repo / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("changed\n", encoding="utf-8")
            _git("add", "-A")
            _git("commit", "-m", "change")
            head_sha = _git("rev-parse", "HEAD")

            env = os.environ.copy()
            env["STEPCOVNET_WSL_PYTHON"] = str(fake_py)
            stdin_line = f"refs/heads/master {head_sha} refs/heads/master {base_sha}\n"
            res = subprocess.run(
                ["bash", str(PRE_PUSH_HOOK)],
                cwd=repo,
                env=env,
                input=stdin_line,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
            if not args_log.is_file():
                return None
            return args_log.read_text(encoding="utf-8").splitlines()

    def test_code_and_package_changes_enable_nbmake(self) -> None:
        for rel in (
            "src/stepcovnet/core/foo.py",
            "tools/visualize_arrow_data.py",
            "notebooks/train_generate_demo.ipynb",
            "pyproject.toml",
            ".github/workflows/pre-submit.yml",
        ):
            with self.subTest(path=rel):
                argv = self._run_hook_with_changed_paths([rel])
                self.assertIsNotNone(argv)
                assert argv is not None
                self.assertIn("pre_submit.py", argv)
                self.assertNotIn("--skip-nbmake", argv)

    def test_tests_or_docs_only_skips_nbmake_and_configs_skips_gate(self) -> None:
        for rel in ("tests/foo_test.py", "docs/README.md"):
            with self.subTest(path=rel):
                argv = self._run_hook_with_changed_paths([rel])
                self.assertIsNotNone(argv)
                assert argv is not None
                self.assertIn("pre_submit.py", argv)
                self.assertIn("--skip-nbmake", argv)

        self.assertIsNone(
            self._run_hook_with_changed_paths(["configs/stage1/example.json"])
        )

    def test_pre_push_hook_and_pre_submit_scrub_git_repo_env_vars(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        import pre_submit  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            child_repo = root / "child_repo"
            child_repo.mkdir()
            leaked_log = root / "leaked_vars.txt"
            fake_py = root / "fake_python.sh"
            fake_py.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                f"env | grep -E '^({'|'.join(_GIT_REPO_ENV_VARS)})=' > '{leaked_log}' || true\n"
                f"git -C '{child_repo}' init -q\n"
                f"git -C '{child_repo}' config user.name 'Child User'\n"
                f"git -C '{child_repo}' config core.hooksPath '/tmp/fake_hooks'\n"
                "exit 0\n",
                encoding="utf-8",
            )
            fake_py.chmod(fake_py.stat().st_mode | stat.S_IXUSR)

            def _git(*cmd: str) -> str:
                return subprocess.run(
                    ["git", *cmd],
                    cwd=repo,
                    env=_clean_git_env(),
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.strip()

            _git("init")
            _git("config", "user.email", "owner@example.com")
            _git("config", "user.name", "Repo Owner")
            (repo / "README.md").write_text("init\n", encoding="utf-8")
            _git("add", "README.md")
            _git("commit", "-m", "init")
            base_sha = _git("rev-parse", "HEAD")

            (repo / "docs_note.md").write_text("updated\n", encoding="utf-8")
            _git("add", "docs_note.md")
            _git("commit", "-m", "docs")
            head_sha = _git("rev-parse", "HEAD")

            repo_git_dir = repo / ".git"
            orig_config = (repo_git_dir / "config").read_bytes()
            polluted = {
                "GIT_DIR": str(repo_git_dir),
                "GIT_WORK_TREE": str(repo),
                "GIT_INDEX_FILE": str(repo_git_dir / "index"),
                "GIT_COMMON_DIR": str(repo_git_dir),
                "GIT_OBJECT_DIRECTORY": str(repo_git_dir / "objects"),
                "GIT_ALTERNATE_OBJECT_DIRECTORIES": str(repo_git_dir / "objects"),
            }
            hook_env = {
                **os.environ,
                **polluted,
                "STEPCOVNET_WSL_PYTHON": str(fake_py),
            }
            res = subprocess.run(
                ["bash", str(PRE_PUSH_HOOK)],
                cwd=repo,
                env=hook_env,
                input=f"refs/heads/master {head_sha} refs/heads/master {base_sha}\n",
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
            self.assertTrue(leaked_log.is_file(), msg="fake_python was not invoked")
            self.assertEqual(leaked_log.read_text(encoding="utf-8").strip(), "")
            self.assertEqual((repo_git_dir / "config").read_bytes(), orig_config)
            self.assertEqual(
                subprocess.run(
                    ["git", "-C", str(child_repo), "config", "--get", "user.name"],
                    env=_clean_git_env(),
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.strip(),
                "Child User",
            )
            self.assertEqual(
                subprocess.run(
                    ["git", "-C", str(child_repo), "config", "--get", "core.hooksPath"],
                    env=_clean_git_env(),
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.strip(),
                "/tmp/fake_hooks",
            )

            # Layer (b): pre_submit scrubs repo-locator vars for child steps and git queries.
            (child_repo / "sentinel_check.py").write_text("x = 1\n", encoding="utf-8")
            with mock.patch.dict(os.environ, polluted, clear=False):
                for for_tests in (False, True):
                    step_env = pre_submit._build_step_env(
                        for_tests=for_tests, allow_gpu=False, root=child_repo
                    )
                    for var in _GIT_REPO_ENV_VARS:
                        self.assertNotIn(var, step_env)
                changed = pre_submit.git_changed_paths(child_repo)
            self.assertIn("sentinel_check.py", changed)
            self.assertEqual((repo_git_dir / "config").read_bytes(), orig_config)


if __name__ == "__main__":
    unittest.main()
