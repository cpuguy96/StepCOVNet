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

            env = _clean_git_env()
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
            "tools/research/visualize_arrow_data.py",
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
        for rel in (
            "tests/foo_test.py",
            "docs/README.md",
            "scripts/git_hooks/pre-push",
            "web/public/samples/fight-for-future.sm",
            "paper/figures/F1_domain_primer.png",
            "resources/architecture.svg",
            "web/src/pages/paper.astro",
            "web/src/components/BenchmarkCharts.tsx",
        ):
            with self.subTest(path=rel):
                argv = self._run_hook_with_changed_paths([rel])
                self.assertIsNotNone(argv)
                assert argv is not None
                self.assertIn("pre_submit.py", argv)
                self.assertIn("--skip-nbmake", argv)

        self.assertIsNone(
            self._run_hook_with_changed_paths(["configs/stage1/example.json"])
        )

    def test_web_asset_changes_trigger_web_check_and_test(self) -> None:
        for asset_path in (
            "paper/figures/F1_domain_primer.png",
            "resources/architecture.svg",
            "configs/generation/champion.json",
        ):
            with self.subTest(path=asset_path), tempfile.TemporaryDirectory() as tmp:
                root = pathlib.Path(tmp)
                repo = root / "repo"
                repo.mkdir()
                (repo / "web" / "node_modules").mkdir(parents=True)
                fake_bin = root / "bin"
                fake_bin.mkdir()
                npm_log = root / "npm_calls.txt"
                fake_npm = fake_bin / "npm"
                fake_npm.write_text(
                    "#!/usr/bin/env bash\n"
                    f"printf '%s\\n' \"$*\" >> '{npm_log}'\n"
                    "exit 0\n",
                    encoding="utf-8",
                )
                fake_npm.chmod(fake_npm.stat().st_mode | stat.S_IXUSR)
                fake_py = root / "fake_py.sh"
                fake_py.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
                fake_py.chmod(fake_py.stat().st_mode | stat.S_IXUSR)

                def _git(*cmd: str, repo_dir: pathlib.Path = repo) -> str:
                    return subprocess.run(
                        ["git", *cmd],
                        cwd=repo_dir,
                        env=_clean_git_env(),
                        check=True,
                        capture_output=True,
                        text=True,
                    ).stdout.strip()

                _git("init")
                _git("config", "user.email", "test@example.com")
                _git("config", "user.name", "Test User")
                (repo / "README.md").write_text("init\n", encoding="utf-8")
                _git("add", "README.md")
                _git("commit", "-m", "init")
                base_sha = _git("rev-parse", "HEAD")

                target = repo / asset_path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("changed\n", encoding="utf-8")
                _git("add", asset_path)
                _git("commit", "-m", f"update {asset_path}")
                head_sha = _git("rev-parse", "HEAD")

                env = _clean_git_env()
                env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
                env["STEPCOVNET_WSL_PYTHON"] = str(fake_py)
                res = subprocess.run(
                    ["bash", str(PRE_PUSH_HOOK)],
                    cwd=repo,
                    env=env,
                    input=f"refs/heads/master {head_sha} refs/heads/master {base_sha}\n",
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
                calls = npm_log.read_text(encoding="utf-8").splitlines()
                self.assertTrue(
                    any(line.endswith(" run check") for line in calls), msg=calls
                )
                self.assertTrue(
                    any(line.endswith(" test") for line in calls), msg=calls
                )

                # Missing npm (and no wsl) must fail closed when web/node_modules exists.
                no_npm_bin = root / "no_npm_bin"
                no_npm_bin.mkdir()
                for tool in ("git", "bash"):
                    found = subprocess.run(
                        ["which", tool],
                        capture_output=True,
                        text=True,
                        check=True,
                    ).stdout.strip()
                    (no_npm_bin / tool).symlink_to(found)
                res_missing = subprocess.run(
                    ["bash", str(PRE_PUSH_HOOK)],
                    cwd=repo,
                    env={**_clean_git_env(), "PATH": str(no_npm_bin)},
                    input=f"refs/heads/master {head_sha} refs/heads/master {base_sha}\n",
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(res_missing.returncode, 1)
                self.assertIn("npm not found on PATH", res_missing.stderr)

    def test_web_package_change_triggers_npm_audit_and_blocks_on_vuln(self) -> None:
        for web_file in ("web/package-lock.json", "web/package.json"):
            with self.subTest(path=web_file), tempfile.TemporaryDirectory() as tmp:
                root = pathlib.Path(tmp)
                repo = root / "repo"
                repo.mkdir()
                fake_bin = root / "bin"
                fake_bin.mkdir()
                audit_log = root / "npm_args.txt"
                fake_npm = fake_bin / "npm"
                fake_npm.write_text(
                    "#!/usr/bin/env bash\n"
                    f"printf '%s\\n' \"$@\" > '{audit_log}'\n"
                    'exit "${FAKE_NPM_EXIT:-0}"\n',
                    encoding="utf-8",
                )
                fake_npm.chmod(fake_npm.stat().st_mode | stat.S_IXUSR)

                def _git(*cmd: str, repo_dir: pathlib.Path = repo) -> str:
                    return subprocess.run(
                        ["git", *cmd],
                        cwd=repo_dir,
                        env=_clean_git_env(),
                        check=True,
                        capture_output=True,
                        text=True,
                    ).stdout.strip()

                _git("init")
                _git("config", "user.email", "test@example.com")
                _git("config", "user.name", "Test User")
                (repo / "README.md").write_text("init\n", encoding="utf-8")
                _git("add", "README.md")
                _git("commit", "-m", "init")
                base_sha = _git("rev-parse", "HEAD")

                target = repo / web_file
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("{}\n", encoding="utf-8")
                _git("add", web_file)
                _git("commit", "-m", f"update {web_file}")
                head_sha = _git("rev-parse", "HEAD")

                base_env = _clean_git_env()
                base_env["PATH"] = f"{fake_bin}:{base_env.get('PATH', '')}"
                stdin_line = (
                    f"refs/heads/master {head_sha} refs/heads/master {base_sha}\n"
                )

                res_ok = subprocess.run(
                    ["bash", str(PRE_PUSH_HOOK)],
                    cwd=repo,
                    env={**base_env, "FAKE_NPM_EXIT": "0"},
                    input=stdin_line,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    res_ok.returncode, 0, msg=res_ok.stdout + res_ok.stderr
                )
                logged = audit_log.read_text(encoding="utf-8").splitlines()
                self.assertIn("--audit-level=moderate", logged)
                self.assertIn("audit", logged)

                res_fail = subprocess.run(
                    ["bash", str(PRE_PUSH_HOOK)],
                    cwd=repo,
                    env={**base_env, "FAKE_NPM_EXIT": "1"},
                    input=stdin_line,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(res_fail.returncode, 1)
                self.assertIn(
                    "npm audit found moderate+ vulnerabilities", res_fail.stderr
                )

                # Missing npm (and no wsl) must fail closed.
                no_npm_bin = root / "no_npm_bin"
                no_npm_bin.mkdir()
                for tool in ("git", "bash"):
                    found = subprocess.run(
                        ["which", tool],
                        capture_output=True,
                        text=True,
                        check=True,
                    ).stdout.strip()
                    (no_npm_bin / tool).symlink_to(found)
                res_missing = subprocess.run(
                    ["bash", str(PRE_PUSH_HOOK)],
                    cwd=repo,
                    env={**_clean_git_env(), "PATH": str(no_npm_bin)},
                    input=stdin_line,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(res_missing.returncode, 1)
                self.assertIn("npm not found on PATH", res_missing.stderr)

    def test_new_branch_multi_commit_push_checks_earlier_web_package_commit(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            fake_bin = root / "bin"
            fake_bin.mkdir()
            audit_log = root / "npm_args.txt"
            fake_npm = fake_bin / "npm"
            fake_npm.write_text(
                f"#!/usr/bin/env bash\nprintf '%s\\n' \"$@\" > '{audit_log}'\nexit 0\n",
                encoding="utf-8",
            )
            fake_npm.chmod(fake_npm.stat().st_mode | stat.S_IXUSR)

            def _git(*cmd: str) -> str:
                return subprocess.run(
                    ["git", *cmd],
                    cwd=repo,
                    env=_clean_git_env(),
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.strip()

            _git("init", "-b", "master")
            _git("config", "user.email", "test@example.com")
            _git("config", "user.name", "Test User")
            (repo / "README.md").write_text("init\n", encoding="utf-8")
            _git("add", "README.md")
            _git("commit", "-m", "init")
            base_sha = _git("rev-parse", "HEAD")
            _git("update-ref", "refs/remotes/origin/master", base_sha)

            # Commit 1 touches web/package.json; commit 2 touches only a config json.
            (repo / "web").mkdir()
            (repo / "web" / "package.json").write_text("{}\n", encoding="utf-8")
            _git("add", "web/package.json")
            _git("commit", "-m", "web deps")
            (repo / "configs").mkdir()
            (repo / "configs" / "x.json").write_text("{}\n", encoding="utf-8")
            _git("add", "configs/x.json")
            _git("commit", "-m", "config only")
            head_sha = _git("rev-parse", "HEAD")

            zero_sha = "0" * 40
            base_env = _clean_git_env()
            base_env["PATH"] = f"{fake_bin}:{base_env.get('PATH', '')}"
            res = subprocess.run(
                ["bash", str(PRE_PUSH_HOOK)],
                cwd=repo,
                env=base_env,
                input=f"refs/heads/feat {head_sha} refs/heads/feat {zero_sha}\n",
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
            self.assertTrue(audit_log.is_file())
            self.assertIn(
                "--audit-level=moderate", audit_log.read_text(encoding="utf-8")
            )

    def test_missing_remote_sha_fails_closed_running_gate_and_web_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            fake_bin = root / "bin"
            fake_bin.mkdir()
            audit_log = root / "npm_args.txt"
            py_log = root / "py_args.txt"
            fake_npm = fake_bin / "npm"
            fake_npm.write_text(
                f"#!/usr/bin/env bash\nprintf '%s\\n' \"$@\" > '{audit_log}'\nexit 0\n",
                encoding="utf-8",
            )
            fake_npm.chmod(fake_npm.stat().st_mode | stat.S_IXUSR)
            fake_py = root / "fake_py.sh"
            fake_py.write_text(
                f"#!/usr/bin/env bash\nprintf '%s\\n' \"$@\" > '{py_log}'\nexit 0\n",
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

            _git("init", "-b", "master")
            _git("config", "user.email", "test@example.com")
            _git("config", "user.name", "Test User")
            (repo / "web").mkdir()
            (repo / "web" / "package.json").write_text("{}\n", encoding="utf-8")
            _git("add", "web/package.json")
            _git("commit", "-m", "init")
            head_sha = _git("rev-parse", "HEAD")

            missing_remote_sha = "1" * 40
            base_env = _clean_git_env()
            base_env["PATH"] = f"{fake_bin}:{base_env.get('PATH', '')}"
            base_env["STEPCOVNET_WSL_PYTHON"] = str(fake_py)
            res = subprocess.run(
                ["bash", str(PRE_PUSH_HOOK)],
                cwd=repo,
                env=base_env,
                input=f"refs/heads/master {head_sha} refs/heads/master {missing_remote_sha}\n",
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
            self.assertTrue(audit_log.is_file())
            self.assertTrue(py_log.is_file())
            py_args = py_log.read_text(encoding="utf-8").splitlines()
            self.assertIn("pre_submit.py", py_args)
            self.assertNotIn("--skip-nbmake", py_args)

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

    def test_mobile_changes_trigger_mobile_audit_check_and_test(self) -> None:
        for rel, expect_audit in (
            ("mobile/src/App.tsx", False),
            ("web/src/styles/tokens.css", False),
            ("mobile/package-lock.json", True),
        ):
            with self.subTest(path=rel), tempfile.TemporaryDirectory() as tmp:
                root = pathlib.Path(tmp)
                repo = root / "repo"
                repo.mkdir()
                (repo / "mobile" / "node_modules").mkdir(parents=True)
                fake_bin = root / "bin"
                fake_bin.mkdir()
                npm_log = root / "npm_calls.txt"
                fake_npm = fake_bin / "npm"
                fake_npm.write_text(
                    "#!/usr/bin/env bash\n"
                    f"printf '%s\\n' \"$*\" >> '{npm_log}'\n"
                    "exit 0\n",
                    encoding="utf-8",
                )
                fake_npm.chmod(fake_npm.stat().st_mode | stat.S_IXUSR)
                fake_py = root / "fake_py.sh"
                fake_py.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
                fake_py.chmod(fake_py.stat().st_mode | stat.S_IXUSR)

                def _git(*cmd: str, repo_dir: pathlib.Path = repo) -> str:
                    return subprocess.run(
                        ["git", *cmd],
                        cwd=repo_dir,
                        env=_clean_git_env(),
                        check=True,
                        capture_output=True,
                        text=True,
                    ).stdout.strip()

                _git("init")
                _git("config", "user.email", "test@example.com")
                _git("config", "user.name", "Test User")
                (repo / "README.md").write_text("init\n", encoding="utf-8")
                _git("add", "README.md")
                _git("commit", "-m", "init")
                base_sha = _git("rev-parse", "HEAD")

                target = repo / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("changed\n", encoding="utf-8")
                _git("add", "-A")
                _git("commit", "-m", "mobile change")
                head_sha = _git("rev-parse", "HEAD")

                env = _clean_git_env()
                env["PATH"] = f"{fake_bin}{os.pathsep}{env.get('PATH', '')}"
                env["STEPCOVNET_WSL_PYTHON"] = str(fake_py)
                res = subprocess.run(
                    ["bash", str(PRE_PUSH_HOOK)],
                    cwd=repo,
                    env=env,
                    input=f"refs/heads/master {head_sha} refs/heads/master {base_sha}\n",
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
                calls = npm_log.read_text(encoding="utf-8").splitlines()
                self.assertTrue(
                    any(
                        "--prefix" in c and "mobile" in c and "run check" in c
                        for c in calls
                    ),
                    msg=f"Expected mobile run check in {calls}",
                )
                self.assertTrue(
                    any(
                        "--prefix" in c and "mobile" in c and c.endswith("test")
                        for c in calls
                    ),
                    msg=f"Expected mobile test in {calls}",
                )
                has_audit = any(
                    "--prefix" in c
                    and "mobile" in c
                    and "audit --audit-level=moderate" in c
                    for c in calls
                )
                self.assertEqual(has_audit, expect_audit, msg=f"calls={calls}")

    def test_mobile_hook_skip_and_fail_closed_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            repo, fake_bin, no_npm_bin = (
                root / "repo",
                root / "bin",
                root / "no_npm_bin",
            )
            for d in (repo, fake_bin, no_npm_bin):
                d.mkdir()
            npm_log = root / "npm_calls.txt"
            fake_npm = fake_bin / "npm"
            fake_npm.write_text(
                "#!/usr/bin/env bash\n"
                f"printf '%s\\n' \"$*\" >> '{npm_log}'\n"
                'exit "${FAKE_NPM_EXIT:-0}"\n',
                encoding="utf-8",
            )
            fake_npm.chmod(fake_npm.stat().st_mode | stat.S_IXUSR)
            for tool in ("git", "bash"):
                found = subprocess.run(
                    ["which", tool], capture_output=True, text=True, check=True
                ).stdout.strip()
                (no_npm_bin / tool).symlink_to(found)

            def _git(*cmd: str) -> str:
                return subprocess.run(
                    ["git", *cmd],
                    cwd=repo,
                    env=_clean_git_env(),
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.strip()

            def _run_hook(
                env: dict[str, str], head: str, base: str
            ) -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    ["bash", str(PRE_PUSH_HOOK)],
                    cwd=repo,
                    env=env,
                    input=f"refs/heads/master {head} refs/heads/master {base}\n",
                    capture_output=True,
                    text=True,
                    check=False,
                )

            _git("init")
            _git("config", "user.email", "test@example.com")
            _git("config", "user.name", "Test User")
            (repo / "README.md").write_text("init\n", encoding="utf-8")
            _git("add", "README.md")
            _git("commit", "-m", "init")
            base_sha = _git("rev-parse", "HEAD")

            # 1) Without mobile/node_modules, mobile/src edits skip check/test cleanly.
            app_file = repo / "mobile" / "src" / "App.tsx"
            app_file.parent.mkdir(parents=True, exist_ok=True)
            app_file.write_text("export const x = 1;\n", encoding="utf-8")
            _git("add", "-A")
            _git("commit", "-m", "mobile app edit")
            app_sha = _git("rev-parse", "HEAD")

            base_env = _clean_git_env()
            base_env["PATH"] = f"{fake_bin}{os.pathsep}{base_env.get('PATH', '')}"
            no_npm_env = {**_clean_git_env(), "PATH": str(no_npm_bin)}

            res_skip = _run_hook(base_env, app_sha, base_sha)
            self.assertEqual(
                res_skip.returncode, 0, msg=res_skip.stdout + res_skip.stderr
            )
            self.assertFalse(npm_log.exists())

            # 2) Without mobile/node_modules, mobile/package-lock.json still runs audit
            #    and skips check/test; failing audit or missing npm fails closed.
            (repo / "mobile" / "package-lock.json").write_text("{}\n", encoding="utf-8")
            _git("add", "-A")
            _git("commit", "-m", "mobile lockfile edit")
            lock_sha = _git("rev-parse", "HEAD")

            res_audit_ok = _run_hook(
                {**base_env, "FAKE_NPM_EXIT": "0"}, lock_sha, app_sha
            )
            self.assertEqual(
                res_audit_ok.returncode,
                0,
                msg=res_audit_ok.stdout + res_audit_ok.stderr,
            )
            calls = npm_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(calls), 1, msg=f"Expected only audit call: {calls}")
            self.assertIn("audit --audit-level=moderate", calls[0])

            res_audit_fail = _run_hook(
                {**base_env, "FAKE_NPM_EXIT": "1"}, lock_sha, app_sha
            )
            self.assertEqual(res_audit_fail.returncode, 1)
            self.assertIn(
                "mobile npm audit found moderate+ vulnerabilities",
                res_audit_fail.stderr,
            )

            res_audit_no_npm = _run_hook(no_npm_env, lock_sha, app_sha)
            self.assertEqual(res_audit_no_npm.returncode, 1)
            self.assertIn("npm not found on PATH", res_audit_no_npm.stderr)

            # 3) With mobile/node_modules, failing check/test or missing npm fails closed.
            (repo / "mobile" / "node_modules").mkdir(parents=True)
            res_check_fail = _run_hook(
                {**base_env, "FAKE_NPM_EXIT": "1"}, app_sha, base_sha
            )
            self.assertEqual(res_check_fail.returncode, 1)
            self.assertIn("mobile check/test failed", res_check_fail.stderr)

            res_check_no_npm = _run_hook(no_npm_env, app_sha, base_sha)
            self.assertEqual(res_check_no_npm.returncode, 1)
            self.assertIn("npm not found on PATH", res_check_no_npm.stderr)


if __name__ == "__main__":
    unittest.main()
