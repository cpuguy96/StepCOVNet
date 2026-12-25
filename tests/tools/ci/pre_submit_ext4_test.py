from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

from tools.ci import pre_submit_ext4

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


def _git(repo: pathlib.Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        env=_clean_git_env(),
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


def test_pre_submit_ext4_edge_helpers_and_fallbacks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest import mock

    # _parse_porcelain_z handles short tokens, renames, and duplicates.
    raw = b"M  a.py\0R  new.py\0old.py\0xy\0M  a.py\0"
    assert pre_submit_ext4._parse_porcelain_z(raw) == ["a.py", "new.py", "old.py"]

    # win32 short-circuit.
    monkeypatch.setattr(pre_submit_ext4.sys, "platform", "win32")
    with pre_submit_ext4.synced_ext4_mirror(tmp_path) as (m, mode, n, _):
        assert m == tmp_path.resolve() and mode == "disabled" and n == 0
    monkeypatch.setattr(pre_submit_ext4.sys, "platform", "linux")

    # _load_state handles bad JSON & list.
    st = tmp_path / "state.json"
    st.write_text("{bad", encoding="utf-8")
    assert pre_submit_ext4._load_state(st) == {}
    st.write_text("[]", encoding="utf-8")
    assert pre_submit_ext4._load_state(st) == {}

    # _copy_or_remove_relpath handles symlinks, dirs replaced by files/symlinks/deletions.
    src = tmp_path / "s"
    dst = tmp_path / "d"
    src.mkdir()
    dst.mkdir()
    (src / "f.txt").write_text("hi", encoding="utf-8")
    (src / "lnk").symlink_to("f.txt")
    (dst / "lnk").mkdir()
    pre_submit_ext4._copy_or_remove_relpath(src, dst, "lnk")
    assert (dst / "lnk").is_symlink()
    (dst / "f.txt").mkdir()
    pre_submit_ext4._copy_or_remove_relpath(src, dst, "f.txt")
    assert (dst / "f.txt").is_file()
    (dst / "gone_dir").mkdir()
    pre_submit_ext4._copy_or_remove_relpath(src, dst, "gone_dir")
    assert not (dst / "gone_dir").exists()
    (dst / "f_lnk").symlink_to("missing")
    pre_submit_ext4._copy_or_remove_relpath(src, dst, "f_lnk")
    assert not (dst / "f_lnk").exists()
    (dst / "f_replace").symlink_to("missing")
    (src / "f_replace").write_text("ok", encoding="utf-8")
    pre_submit_ext4._copy_or_remove_relpath(src, dst, "f_replace")
    assert (dst / "f_replace").is_file() and not (dst / "f_replace").is_symlink()

    # _ensure_asset_symlinks removes stale symlink when src removed or retargeted, keeps real dir.
    (dst / "data").symlink_to(tmp_path / "old_target")
    pre_submit_ext4._ensure_asset_symlinks(src, dst)
    assert not (dst / "data").exists()
    (src / "data").mkdir()
    (dst / "data").symlink_to(tmp_path / "old_target")
    pre_submit_ext4._ensure_asset_symlinks(src, dst)
    assert (dst / "data").resolve() == (src / "data").resolve()
    (dst / "models").mkdir()
    (src / "models").mkdir()
    pre_submit_ext4._ensure_asset_symlinks(src, dst)
    assert not (dst / "models").is_symlink()

    # _sync_local_agent_evals deletes stale eval file on mirror.
    stale = dst / ".agents" / "rules" / "evals" / "old.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{}", encoding="utf-8")
    pre_submit_ext4._sync_local_agent_evals(src, dst)
    assert not stale.exists()

    # _cold_sync_files fallback when rsync unavailable.
    with mock.patch.object(
        pre_submit_ext4.shutil, "which", return_value=None, autospec=True
    ):
        pre_submit_ext4._cold_sync_files(src, dst, ["f.txt"])

    # _list_repo_files & _sync_git_metadata failure paths.
    with mock.patch.object(
        pre_submit_ext4.subprocess,
        "run",
        return_value=subprocess.CompletedProcess([], 1, b"", b"err"),
        autospec=True,
    ):
        with pytest.raises(RuntimeError):
            pre_submit_ext4._list_repo_files(src)
        assert pre_submit_ext4._sync_git_metadata(src, dst) is False
    # init failure in _sync_git_metadata.
    empty_dst = tmp_path / "empty_dst"
    empty_dst.mkdir()
    with mock.patch.object(
        pre_submit_ext4.subprocess,
        "run",
        side_effect=[
            subprocess.CompletedProcess([], 0, ".git\n", ""),
            subprocess.CompletedProcess([], 0, ".git\n", ""),
            subprocess.CompletedProcess([], 1, "", "init fail"),
        ],
        autospec=True,
    ):
        assert pre_submit_ext4._sync_git_metadata(src, empty_dst) is False

    # _parse_porcelain_z rename with duplicate old_rel skipped.
    assert pre_submit_ext4._parse_porcelain_z(b"R  a.py\0a.py\0") == ["a.py"]
    # _sync_git_metadata with packed-refs copied and removed, plus dst_refs cleanup.
    src_g = tmp_path / "sg"
    dst_g = tmp_path / "dg"
    (src_g / "refs").mkdir(parents=True)
    (src_g / "refs" / "heads").mkdir()
    (src_g / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (src_g / "packed-refs").write_text("# pack\n", encoding="utf-8")
    (dst_g / ".git" / "refs").mkdir(parents=True)
    (dst_g / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    with mock.patch.object(
        pre_submit_ext4.subprocess,
        "run",
        side_effect=[
            subprocess.CompletedProcess([], 0, str(src_g) + "\n", ""),
            subprocess.CompletedProcess([], 0, str(src_g) + "\n", ""),
            subprocess.CompletedProcess([], 0, "", ""),
        ],
        autospec=True,
    ):
        assert pre_submit_ext4._sync_git_metadata(src, dst_g) is True
    assert (dst_g / ".git" / "packed-refs").is_file()
    (src_g / "packed-refs").unlink()
    shutil.rmtree(src_g / "refs")
    (src_g / "HEAD").unlink()
    with mock.patch.object(
        pre_submit_ext4.subprocess,
        "run",
        side_effect=[
            subprocess.CompletedProcess([], 0, str(src_g) + "\n", ""),
            subprocess.CompletedProcess([], 0, str(src_g) + "\n", ""),
            subprocess.CompletedProcess([], 0, "", ""),
        ],
        autospec=True,
    ):
        assert pre_submit_ext4._sync_git_metadata(src, dst_g) is True
    assert not (dst_g / ".git" / "packed-refs").exists()
    # _copy_or_remove_relpath symlink replacing existing file; rsync non-zero fallback.
    (dst / "lnk_f").write_text("old", encoding="utf-8")
    pre_submit_ext4._copy_or_remove_relpath(src, dst, "lnk")
    (src / "lnk2").symlink_to("f.txt")
    (dst / "lnk2").write_text("old", encoding="utf-8")
    pre_submit_ext4._copy_or_remove_relpath(src, dst, "lnk2")
    assert (dst / "lnk2").is_symlink()
    with (
        mock.patch.object(
            pre_submit_ext4.shutil,
            "which",
            return_value="/usr/bin/rsync",
            autospec=True,
        ),
        mock.patch.object(
            pre_submit_ext4.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 1, "", "rsync fail"),
            autospec=True,
        ),
    ):
        pre_submit_ext4._cold_sync_files(src, dst, ["f.txt"])
    # synced_ext4_mirror: porcelain failure, invalid prev_head, diff failure, sync_git_metadata failure.
    cache_b = tmp_path / "cache"
    with (
        mock.patch.object(
            pre_submit_ext4.subprocess,
            "run",
            side_effect=[
                subprocess.CompletedProcess([], 0, "abc123\n", ""),
                subprocess.CompletedProcess([], 1, b"", b"err"),
            ],
            autospec=True,
        ),
        pre_submit_ext4.synced_ext4_mirror(src, cache_base=cache_b) as (
            _m,
            mode,
            _n,
            _s,
        ),
    ):
        assert mode == "disabled"
    mirror = pre_submit_ext4.default_mirror_root(src.resolve(), cache_base=cache_b)
    (mirror / ".git").mkdir(parents=True, exist_ok=True)
    (mirror / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (mirror / "stale_file").write_text("x", encoding="utf-8")
    (mirror / "stale_dir").mkdir(exist_ok=True)
    (mirror / pre_submit_ext4._STATE_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": pre_submit_ext4._STATE_SCHEMA_VERSION,
                "source_root": str(src.resolve()),
                "head": "oldhead",
                "dirty_paths": ["f.txt"],
            }
        ),
        encoding="utf-8",
    )
    with (
        mock.patch.object(
            pre_submit_ext4.subprocess,
            "run",
            side_effect=[
                subprocess.CompletedProcess([], 0, "newhead\n", ""),
                subprocess.CompletedProcess([], 0, b"", b""),
                subprocess.CompletedProcess([], 1, "", "missing commit"),
                subprocess.CompletedProcess([], 0, b"f.txt\0", b""),
                subprocess.CompletedProcess([], 1, "", "no git dir"),
                subprocess.CompletedProcess([], 1, "", "no common dir"),
                subprocess.CompletedProcess([], 1, "", "ls-files fail"),
            ],
            autospec=True,
        ),
        pre_submit_ext4.synced_ext4_mirror(src, cache_base=cache_b) as (
            _m,
            mode,
            _n,
            _s,
        ),
    ):
        assert mode == "disabled"
    # Warm sync with diff_proc failing falls back to cold; valid prev_head with dirty_paths.
    (mirror / pre_submit_ext4._STATE_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": pre_submit_ext4._STATE_SCHEMA_VERSION,
                "source_root": str(src.resolve()),
                "head": "oldhead",
                "dirty_paths": ["f.txt"],
            }
        ),
        encoding="utf-8",
    )
    with (
        mock.patch.object(
            pre_submit_ext4.subprocess,
            "run",
            side_effect=[
                subprocess.CompletedProcess([], 0, "newhead\n", ""),
                subprocess.CompletedProcess([], 0, b"", b""),
                subprocess.CompletedProcess([], 0, "", ""),
                subprocess.CompletedProcess([], 1, b"", b"diff fail"),
                subprocess.CompletedProcess([], 0, b"f.txt\0", b""),
                subprocess.CompletedProcess([], 1, "", "no git dir"),
                subprocess.CompletedProcess([], 1, "", "no common dir"),
                subprocess.CompletedProcess([], 1, "", "ls-files fail"),
            ],
            autospec=True,
        ),
        pre_submit_ext4.synced_ext4_mirror(src, cache_base=cache_b) as (
            _m,
            mode,
            _n,
            _s,
        ),
    ):
        assert mode == "disabled"
    # Remaining pre_submit_ext4 branch arcs:
    # 183->185 dst_refs absent; 222->221/235->234 dir matching eval glob;
    # 250->252 symlink dst absent; 260->exit src is dir; 263->exit src+dst absent;
    # 378->380 dirty_paths not a list.
    src_g2 = tmp_path / "sg2"
    dst_g2 = tmp_path / "dg2"
    (src_g2 / "refs").mkdir(parents=True)
    (dst_g2 / ".git").mkdir(parents=True)
    with mock.patch.object(
        pre_submit_ext4.subprocess,
        "run",
        side_effect=[
            subprocess.CompletedProcess([], 0, str(src_g2) + "\n", ""),
            subprocess.CompletedProcess([], 0, str(src_g2) + "\n", ""),
            subprocess.CompletedProcess([], 0, "", ""),
            subprocess.CompletedProcess([], 0, "", ""),
        ],
        autospec=True,
    ):
        assert pre_submit_ext4._sync_git_metadata(src, dst_g2) is True
    (src / ".agents" / "rules" / "evals" / "dir.json").mkdir(parents=True)
    (dst / ".agents" / "rules" / "evals" / "dir.json").mkdir(parents=True)
    pre_submit_ext4._sync_local_agent_evals(src, dst)
    (src / "lnk_fresh").symlink_to("f.txt")
    pre_submit_ext4._copy_or_remove_relpath(src, dst, "lnk_fresh")
    assert (dst / "lnk_fresh").is_symlink()
    (src / "plain_dir").mkdir()
    pre_submit_ext4._copy_or_remove_relpath(src, dst, "plain_dir")
    pre_submit_ext4._copy_or_remove_relpath(src, dst, "never_existed")
    (mirror / pre_submit_ext4._STATE_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": pre_submit_ext4._STATE_SCHEMA_VERSION,
                "source_root": str(src.resolve()),
                "head": "samehead",
                "dirty_paths": "not-a-list",
            }
        ),
        encoding="utf-8",
    )
    with (
        mock.patch.object(
            pre_submit_ext4.subprocess,
            "run",
            side_effect=[
                subprocess.CompletedProcess([], 0, "samehead\n", ""),
                subprocess.CompletedProcess([], 0, b"", b""),
                subprocess.CompletedProcess([], 1, "", "no git dir"),
                subprocess.CompletedProcess([], 1, "", "no common dir"),
            ],
            autospec=True,
        ),
        pre_submit_ext4.synced_ext4_mirror(src, cache_base=cache_b) as (_m, m2, _n, _s),
    ):
        assert m2 == "disabled"
