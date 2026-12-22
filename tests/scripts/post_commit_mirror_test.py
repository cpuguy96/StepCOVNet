from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
POST_COMMIT_HOOK = REPO_ROOT / "scripts" / "git_hooks" / "post-commit"
POST_MERGE_HOOK = REPO_ROOT / "scripts" / "git_hooks" / "post-merge"


def _git(repo: pathlib.Path, *args: str, env: dict[str, str] | None = None) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    return proc.stdout.strip()


@unittest.skipIf(shutil.which("bash") is None, "bash required for git hook test")
class PostCommitMirrorHookTest(unittest.TestCase):
    def test_post_commit_syncs_clean_mirror_and_preserves_dirty_mirror(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            primary = root / "primary"
            mirror = root / "mirror"
            primary.mkdir()
            hooks_dir = root / "hooks"
            hooks_dir.mkdir()
            for hook in (POST_COMMIT_HOOK, POST_MERGE_HOOK):
                dst = hooks_dir / hook.name
                shutil.copy2(hook, dst)
                dst.chmod(0o755)

            env = {
                **os.environ,
                "STEPCOVNET_MIRROR_SYNC_FOREGROUND": "1",
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@example.com",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@example.com",
            }
            _git(primary, "init", "-b", "master", env=env)
            _git(primary, "config", "core.hooksPath", str(hooks_dir), env=env)
            (primary / "a.txt").write_text("v1\n", encoding="utf-8")
            _git(primary, "add", "a.txt", env=env)
            # Without stepcovnet.mirrorRepo set, hook is a clean no-op.
            _git(primary, "commit", "-m", "init", env=env)

            subprocess.run(
                ["git", "clone", str(primary), str(mirror)],
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )
            _git(mirror, "config", "core.hooksPath", str(hooks_dir), env=env)
            _git(primary, "config", "stepcovnet.mirrorRepo", str(mirror), env=env)
            _git(mirror, "config", "stepcovnet.mirrorRepo", str(primary), env=env)

            # 1. Clean mirror auto-fast-forwards on `git commit -a` (tests GIT_INDEX_FILE scrub).
            (primary / "a.txt").write_text("v2\n", encoding="utf-8")
            _git(primary, "commit", "-a", "-m", "v2", env=env)
            self.assertEqual(
                _git(mirror, "rev-parse", "HEAD", env=env),
                _git(primary, "rev-parse", "HEAD", env=env),
            )
            self.assertEqual((mirror / "a.txt").read_text(encoding="utf-8"), "v2\n")

            # 2. Amended (non-FF) commit still updates mirror's local_mirror ref without error.
            (primary / "a.txt").write_text("v2-amended\n", encoding="utf-8")
            _git(primary, "commit", "-a", "--amend", "-m", "v2-amended", env=env)
            self.assertEqual(
                _git(mirror, "rev-parse", "refs/remotes/local_mirror/master", env=env),
                _git(primary, "rev-parse", "HEAD", env=env),
            )
            # Re-align mirror to amended HEAD, then verify post-merge hook also syncs.
            _git(mirror, "reset", "--hard", "refs/remotes/local_mirror/master", env=env)
            _git(primary, "checkout", "-b", "feat", env=env)
            (primary / "b.txt").write_text("feat\n", encoding="utf-8")
            _git(primary, "add", "b.txt", env=env)
            _git(primary, "commit", "-m", "feat", env=env)
            _git(primary, "checkout", "master", env=env)
            _git(primary, "merge", "--no-ff", "feat", "-m", "merge feat", env=env)
            self.assertEqual(
                _git(mirror, "rev-parse", "HEAD", env=env),
                _git(primary, "rev-parse", "HEAD", env=env),
            )
            self.assertEqual((mirror / "b.txt").read_text(encoding="utf-8"), "feat\n")

            # 3. Dirty mirror keeps its uncommitted WIP untouched (no clobber).
            (mirror / "a.txt").write_text("local-wip\n", encoding="utf-8")
            (primary / "a.txt").write_text("v3\n", encoding="utf-8")
            _git(primary, "add", "a.txt", env=env)
            _git(primary, "commit", "-m", "v3", env=env)
            self.assertEqual(
                (mirror / "a.txt").read_text(encoding="utf-8"), "local-wip\n"
            )
            # Remote-tracking ref is still updated so mirror sees the new commit.
            self.assertEqual(
                _git(mirror, "rev-parse", "refs/remotes/local_mirror/master", env=env),
                _git(primary, "rev-parse", "HEAD", env=env),
            )
