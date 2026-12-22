from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest

from tools import pre_submit_ext4


def _git(repo: pathlib.Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX flock and symlinks required")
def test_synced_ext4_mirror_cold_warm_renames_worktree_and_hook_env_isolation(
    tmp_path: pathlib.Path,
) -> None:
    src = tmp_path / "src_repo"
    cache_base = tmp_path / "ext4_cache"
    src.mkdir()
    _git(src, "init", "-q")
    _git(src, "config", "user.email", "test@example.com")
    _git(src, "config", "user.name", "Test User")

    (src / "a.py").write_text("x = 1\n", encoding="utf-8")
    (src / "b.py").write_text("y = 2\n", encoding="utf-8")
    (src / "data").mkdir()
    (src / "data" / "big.bin").write_bytes(b"1234")
    (src / ".gitignore").write_text("data/\n.agents/rules/evals/\n", encoding="utf-8")
    eval_file = src / ".agents" / "rules" / "evals" / "demo.json"
    eval_file.parent.mkdir(parents=True)
    eval_file.write_text('{"ok": true}\n', encoding="utf-8")
    _git(src, "add", "a.py", "b.py", ".gitignore")
    _git(src, "commit", "-q", "-m", "init")

    src_index = src / ".git" / "index"
    orig_index_bytes = src_index.read_bytes()

    # 1) Cold sync copies tracked files, symlinks heavy asset dirs, mirrors local evals,
    # and ignores polluted hook GIT_DIR / GIT_INDEX_FILE so source .git/index is untouched.
    old_git_dir = os.environ.get("GIT_DIR")
    old_git_idx = os.environ.get("GIT_INDEX_FILE")
    os.environ["GIT_DIR"] = str(src / ".git")
    os.environ["GIT_INDEX_FILE"] = str(src_index)
    try:
        with pre_submit_ext4.synced_ext4_mirror(src, cache_base=cache_base) as (
            mirror,
            mode,
            n_synced,
            _elapsed,
        ):
            assert mode == "cold"
            assert n_synced >= 3
            assert (mirror / "a.py").read_text(encoding="utf-8") == "x = 1\n"
            assert (mirror / "data").is_symlink()
            assert (mirror / "data" / "big.bin").read_bytes() == b"1234"
            assert (mirror / ".agents" / "rules" / "evals" / "demo.json").is_file()
            ls_out = _git(
                mirror, "ls-files", "--cached", "--others", "--exclude-standard"
            )
            assert "a.py" in ls_out and "b.py" in ls_out
    finally:
        if old_git_dir is None:
            os.environ.pop("GIT_DIR", None)
        else:
            os.environ["GIT_DIR"] = old_git_dir
        if old_git_idx is None:
            os.environ.pop("GIT_INDEX_FILE", None)
        else:
            os.environ["GIT_INDEX_FILE"] = old_git_idx

    assert src_index.read_bytes() == orig_index_bytes

    # 2) Warm sync picks up modified, untracked, and deleted files incrementally.
    (src / "a.py").write_text("x = 99\n", encoding="utf-8")
    (src / "untracked.py").write_text("u = 3\n", encoding="utf-8")
    (src / "b.py").unlink()
    with pre_submit_ext4.synced_ext4_mirror(src, cache_base=cache_base) as (
        mirror,
        mode,
        n_synced,
        _elapsed,
    ):
        assert mode == "warm"
        assert n_synced == 3
        assert (mirror / "a.py").read_text(encoding="utf-8") == "x = 99\n"
        assert (mirror / "untracked.py").read_text(encoding="utf-8") == "u = 3\n"
        assert not (mirror / "b.py").exists()

    # 3) Reverting dirty files restores them cleanly on the next warm sync.
    _git(src, "checkout", "--", "a.py", "b.py")
    (src / "untracked.py").unlink()
    with pre_submit_ext4.synced_ext4_mirror(src, cache_base=cache_base) as (
        mirror,
        mode,
        _n_synced,
        _elapsed,
    ):
        assert mode == "warm"
        assert (mirror / "a.py").read_text(encoding="utf-8") == "x = 1\n"
        assert (mirror / "b.py").read_text(encoding="utf-8") == "y = 2\n"
        assert not (mirror / "untracked.py").exists()

    # 4) Committed rename (--no-renames) removes the old path and creates the new path.
    _git(src, "mv", "b.py", "b_renamed.py")
    _git(src, "commit", "-q", "-m", "rename b")
    with pre_submit_ext4.synced_ext4_mirror(src, cache_base=cache_base) as (
        mirror,
        mode,
        n_synced,
        _elapsed,
    ):
        assert mode == "warm"
        assert n_synced == 2
        assert not (mirror / "b.py").exists()
        assert (mirror / "b_renamed.py").read_text(encoding="utf-8") == "y = 2\n"

    # 5) Linked git worktree (--git-dir != --git-common-dir) mirrors cleanly.
    wt = tmp_path / "linked_wt"
    _git(src, "worktree", "add", "-q", "-b", "wt-branch", str(wt))
    (wt / "wt_only.py").write_text("w = 7\n", encoding="utf-8")
    with pre_submit_ext4.synced_ext4_mirror(wt, cache_base=cache_base) as (
        wt_mirror,
        wt_mode,
        _wt_n,
        _wt_s,
    ):
        assert wt_mode == "cold"
        assert (wt_mirror / "wt_only.py").read_text(encoding="utf-8") == "w = 7\n"
        assert (wt_mirror / "b_renamed.py").is_file()


def test_synced_ext4_mirror_non_git_dir_falls_back(tmp_path: pathlib.Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    with pre_submit_ext4.synced_ext4_mirror(plain, cache_base=tmp_path / "cache") as (
        mirror,
        mode,
        n_synced,
        _elapsed,
    ):
        assert mirror == plain.resolve()
        assert mode == "disabled"
        assert n_synced == 0


def test_should_use_ext4_mirror_policy_and_opt_outs() -> None:
    drvfs = pathlib.Path("/mnt/c/Users/dev/StepCOVNet")
    ext4 = pathlib.Path("/home/dev/StepCOVNet")
    assert pre_submit_ext4.should_use_ext4_mirror(drvfs, env={}, platform="linux")
    assert not pre_submit_ext4.should_use_ext4_mirror(ext4, env={}, platform="linux")
    assert not pre_submit_ext4.should_use_ext4_mirror(drvfs, env={}, platform="win32")
    assert not pre_submit_ext4.should_use_ext4_mirror(
        drvfs, no_ext4_mirror=True, env={}, platform="linux"
    )
    assert not pre_submit_ext4.should_use_ext4_mirror(
        drvfs, has_disk_heavy_step=False, env={}, platform="linux"
    )
    assert not pre_submit_ext4.should_use_ext4_mirror(
        drvfs, env={"STEPCOVNET_NO_EXT4_MIRROR": "1"}, platform="linux"
    )
    assert not pre_submit_ext4.should_use_ext4_mirror(
        drvfs, env={"STEPCOVNET_EXT4_MIRROR_ACTIVE": "1"}, platform="linux"
    )
