from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "wsl_setup_ext4_workspace.sh"
_GIT_REPO_ENV_VARS: tuple[str, ...] = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
)


def _clean_git_env() -> dict[str, str]:
    clean = os.environ.copy()
    for var in _GIT_REPO_ENV_VARS:
        clean.pop(var, None)
    return clean


@unittest.skipIf(
    sys.platform == "win32" or shutil.which("bash") is None,
    "requires POSIX bash environment",
)
class WslSetupExt4WorkspaceTests(unittest.TestCase):
    """End-to-end tests for ``scripts/wsl_setup_ext4_workspace.sh``."""

    def test_clones_symlinks_excludes_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            src = root / "src_repo"
            dest = root / "dest_repo"
            src.mkdir()
            (src / "README.md").write_text("# StepCOVNet\n", encoding="utf-8")
            (src / "data").mkdir()
            (src / "data" / "sample.txt").write_text("asset\n", encoding="utf-8")
            (src / "output").mkdir()
            (src / "output" / "chart.sm").write_text("// chart\n", encoding="utf-8")

            git_env = _clean_git_env()
            git_env_cfg = [
                "-c",
                "user.name=Test User",
                "-c",
                "user.email=test@example.com",
            ]
            subprocess.run(
                ["git", "init", "-b", "master"],
                cwd=src,
                env=git_env,
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                ["git", *git_env_cfg, "add", "README.md"],
                cwd=src,
                env=git_env,
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                ["git", *git_env_cfg, "commit", "-m", "init"],
                cwd=src,
                env=git_env,
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                ["git", "remote", "add", "origin", "https://example.com/repo.git"],
                cwd=src,
                env=git_env,
                check=True,
                capture_output=True,
                text=True,
            )

            cmd = [
                "bash",
                str(_SCRIPT_PATH),
                "--src",
                str(src),
                "--dest",
                str(dest),
                "--no-env",
                "--no-fetch",
            ]
            first = subprocess.run(
                cmd, env=git_env, check=True, capture_output=True, text=True
            )
            self.assertIn(f"Workspace: {dest.resolve()}", first.stdout)

            origin_proc = subprocess.run(
                ["git", "-C", str(dest), "remote", "get-url", "origin"],
                env=git_env,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(origin_proc.stdout.strip(), "https://example.com/repo.git")

            hooks_proc = subprocess.run(
                ["git", "-C", str(dest), "config", "--get", "core.hookspath"],
                env=git_env,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(hooks_proc.stdout.strip(), "scripts/git_hooks")

            dest_mirror = subprocess.run(
                ["git", "-C", str(dest), "config", "--get", "stepcovnet.mirrorRepo"],
                env=git_env,
                check=True,
                capture_output=True,
                text=True,
            )
            src_mirror = subprocess.run(
                ["git", "-C", str(src), "config", "--get", "stepcovnet.mirrorRepo"],
                env=git_env,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(dest_mirror.stdout.strip(), str(src.resolve()))
            self.assertEqual(src_mirror.stdout.strip(), str(dest.resolve()))

            self.assertTrue((dest / "data").is_symlink())
            self.assertTrue((dest / "output").is_symlink())
            self.assertEqual((dest / "data").resolve(), (src / "data").resolve())
            self.assertEqual((dest / "output").resolve(), (src / "output").resolve())

            status_proc = subprocess.run(
                ["git", "-C", str(dest), "status", "-s"],
                env=git_env,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(status_proc.stdout.strip(), "")

            subprocess.run(cmd, env=git_env, check=True, capture_output=True, text=True)
            exclude_text = (dest / ".git" / "info" / "exclude").read_text(
                encoding="utf-8"
            )
            self.assertEqual(exclude_text.count("# BEGIN stepcovnet-ext4-symlinks"), 1)


if __name__ == "__main__":
    unittest.main()
