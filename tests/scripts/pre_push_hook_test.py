from __future__ import annotations

import os
import pathlib
import stat
import subprocess
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PRE_PUSH_HOOK = REPO_ROOT / "scripts" / "git_hooks" / "pre-push"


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


if __name__ == "__main__":
    unittest.main()
