from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
POST_COMMIT_HOOK = REPO_ROOT / "scripts" / "git_hooks" / "post-commit"
POST_MERGE_HOOK = REPO_ROOT / "scripts" / "git_hooks" / "post-merge"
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


def _git(repo: pathlib.Path, *args: str, env: dict[str, str] | None = None) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env=_clean_git_env(env),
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
                **_clean_git_env(),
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
                env=_clean_git_env(env),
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

    def test_temp_repo_git_helper_never_mutates_sentinel_git_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            sentinel = root / "sentinel.git"
            sentinel.mkdir()
            _git(sentinel, "init", "--bare")
            orig_config = (sentinel / "config").read_bytes()

            repo = root / "temp_repo"
            repo.mkdir()
            hooks_dir = root / "hooks"
            hooks_dir.mkdir()
            polluted = {
                "GIT_DIR": str(sentinel),
                "GIT_WORK_TREE": str(root / "fake_wt"),
                "GIT_INDEX_FILE": str(sentinel / "index"),
                "GIT_COMMON_DIR": str(sentinel),
                "GIT_OBJECT_DIRECTORY": str(sentinel / "objects"),
                "GIT_ALTERNATE_OBJECT_DIRECTORIES": str(sentinel / "objects"),
            }
            with mock.patch.dict(os.environ, polluted, clear=False):
                _git(repo, "init", "-b", "master")
                _git(repo, "config", "core.hooksPath", str(hooks_dir))
                _git(repo, "config", "user.name", "Test User")
                _git(repo, "config", "user.email", "test@example.com")

            self.assertEqual((sentinel / "config").read_bytes(), orig_config)
            self.assertEqual(
                _git(repo, "config", "--get", "core.hooksPath"), str(hooks_dir)
            )
            self.assertEqual(_git(repo, "config", "--get", "user.name"), "Test User")

    def test_drive_sync_hooks_opt_in_worktree_skip_mirror_guard_and_env_scrub(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            repo = root / "my repo"
            repo.mkdir()
            hooks_dir = root / "hooks"
            hooks_dir.mkdir()
            for hook in (POST_COMMIT_HOOK, POST_MERGE_HOOK):
                dst = hooks_dir / hook.name
                shutil.copy2(hook, dst)
                dst.chmod(0o755)

            marker_log = root / "hook_calls.log"
            scripts_dir = repo / "scripts"
            scripts_dir.mkdir()
            (scripts_dir / "workspace_drive_sync.py").write_text(
                "import os, pathlib, sys\n"
                "leaked = sorted(k for k in os.environ if k.startswith('GIT_DIR') or k == 'GIT_INDEX_FILE')\n"
                f"with pathlib.Path({str(marker_log)!r}).open('a') as f:\n"
                "    f.write('workspace|' + '|'.join(sys.argv[1:]) + '|leaked=' + ','.join(leaked) + '\\n')\n",
                encoding="utf-8",
            )
            (scripts_dir / "sync_generation_models.py").write_text(
                "import os, pathlib, sys\n"
                "leaked = sorted(k for k in os.environ if k.startswith('GIT_DIR') or k == 'GIT_INDEX_FILE')\n"
                f"with pathlib.Path({str(marker_log)!r}).open('a') as f:\n"
                "    f.write('models|' + '|'.join(sys.argv[1:]) + '|leaked=' + ','.join(leaked) + '\\n')\n",
                encoding="utf-8",
            )

            env = {
                **_clean_git_env(),
                "HOME": str(root / "fake_home"),
                "STEPCOVNET_MIRROR_SYNC_FOREGROUND": "1",
                "STEPCOVNET_DRIVE_SYNC_FOREGROUND": "1",
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@example.com",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@example.com",
            }
            _git(repo, "init", "-b", "master", env=env)
            _git(repo, "config", "core.hooksPath", str(hooks_dir), env=env)
            (repo / "README.md").write_text("v1\n", encoding="utf-8")
            _git(repo, "add", "README.md", env=env)
            # Opt-in disabled by default -> zero calls.
            _git(repo, "commit", "-m", "init", env=env)
            self.assertFalse(marker_log.exists())

            # Enable repo-local stepcovnet.driveSync -> commit triggers workspace sync with exact repo path & scrubbed GIT_* env.
            _git(
                repo,
                "config",
                "--local",
                "--bool",
                "stepcovnet.driveSync",
                "true",
                env=env,
            )
            (repo / "README.md").write_text("v2\n", encoding="utf-8")
            _git(repo, "commit", "-a", "-m", "v2", env=env)
            calls = marker_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                calls,
                [f"workspace|--sync|--repo-root|{repo.resolve()}|leaked="],
            )

            # STEPCOVNET_MIRROR_SYNCING=1 suppresses duplicate Drive sync.
            marker_log.unlink()
            (repo / "README.md").write_text("v2b\n", encoding="utf-8")
            _git(
                repo,
                "commit",
                "-a",
                "-m",
                "v2b",
                env={**env, "STEPCOVNET_MIRROR_SYNCING": "1"},
            )
            self.assertFalse(marker_log.exists())

            # Foreground mirror sync MUST NOT leak STEPCOVNET_MIRROR_SYNCING=1
            # into primary clone's Drive sync!
            sibling_mirror = root / "sibling_mirror"
            subprocess.run(
                ["git", "clone", str(repo), str(sibling_mirror)],
                check=True,
                capture_output=True,
                text=True,
                env=_clean_git_env(env),
            )
            _git(repo, "config", "stepcovnet.mirrorRepo", str(sibling_mirror), env=env)
            (repo / "README.md").write_text("v2c\n", encoding="utf-8")
            _git(repo, "commit", "-a", "-m", "v2c", env=env)
            self.assertEqual(
                marker_log.read_text(encoding="utf-8").splitlines(),
                [f"workspace|--sync|--repo-root|{repo.resolve()}|leaked="],
            )
            marker_log.unlink()
            _git(repo, "config", "--unset", "stepcovnet.mirrorRepo", env=env)

            # Linked worktree skips Drive sync even though .git/config is shared.
            wt = root / "linked_wt"
            _git(repo, "worktree", "add", "-b", "wt-branch", str(wt), env=env)
            (wt / "README.md").write_text("wt-edit\n", encoding="utf-8")
            _git(wt, "commit", "-a", "-m", "wt commit", env=env)
            self.assertFalse(marker_log.exists())
            _git(repo, "worktree", "remove", "--force", str(wt), env=env)

            # Merge changing configs/generation/champion.json triggers model pull too.
            _git(repo, "checkout", "-b", "preset-bump", env=env)
            gen_dir = repo / "configs" / "generation"
            gen_dir.mkdir(parents=True)
            (gen_dir / "champion.json").write_text("{}\n", encoding="utf-8")
            _git(repo, "add", "configs/generation/champion.json", env=env)
            _git(repo, "commit", "-m", "bump preset", env=env)
            _git(repo, "checkout", "master", env=env)
            marker_log.unlink()
            _git(repo, "merge", "--no-ff", "preset-bump", "-m", "merge preset", env=env)
            merge_calls = marker_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                merge_calls,
                [
                    f"workspace|--sync|--repo-root|{repo.resolve()}|leaked=",
                    f"models|--pull|--repo-root|{repo.resolve()}|leaked=",
                ],
            )

            # Merge touching a non-JSON file under configs/generation/ skips model pull.
            marker_log.unlink()
            _git(repo, "checkout", "-b", "doc-only", env=env)
            (gen_dir / "README.md").write_text("notes\n", encoding="utf-8")
            _git(repo, "add", "configs/generation/README.md", env=env)
            _git(repo, "commit", "-m", "gen docs", env=env)
            _git(repo, "checkout", "master", env=env)
            marker_log.unlink()
            _git(repo, "merge", "--no-ff", "doc-only", "-m", "merge doc", env=env)
            doc_calls = marker_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                doc_calls,
                [f"workspace|--sync|--repo-root|{repo.resolve()}|leaked="],
            )
